// CyFold GPU Compute Decoder — Fast Profile (Split-Stream LZ + 16 KB Shared-Memory Ring Cache)
// 1 workgroup (32 threads) per independent <= 64 KB block. Owns StoredRaw + Fast blocks (see shaderOwnsMode).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

// 16 KB shared-memory ring buffer caching the most recent 16,384 output bytes (zero VRAM back-ref reads!).
groupshared uint s_ring[4096];

uint loadRingOrVramWord(uint dstBase, uint wordIdx, uint curPos) {
    uint backBytes = curPos - (wordIdx * 4u);
    if (backBytes < 16380u) {
        return s_ring[wordIdx & 4095u];
    }
    return gOutput.Load(dstBase + wordIdx * 4u);
}

uint readBackByteFast(uint dstBase, uint backPos, uint curPos, uint curWord) {
    uint aligned = backPos & ~3u;
    uint word = (aligned == (curPos & ~3u))
                    ? curWord
                    : loadRingOrVramWord(dstBase, aligned >> 2u, curPos);
    return (word >> ((backPos & 3u) * 8u)) & 0xFFu;
}

uint readBackWordUnalignedFast(uint dstBase, uint srcPos, uint curPos) {
    uint wIdx = srcPos >> 2u;
    uint rem = srcPos & 3u;
    uint w0 = loadRingOrVramWord(dstBase, wIdx, curPos);
    if (rem == 0u) {
        return w0;
    }
    uint w1 = loadRingOrVramWord(dstBase, wIdx + 1u, curPos);
    uint shift = rem * 8u;
    return (w0 >> shift) | (w1 << (32u - shift));
}

uint decodeFastWithRingCache(uint payloadOff, uint payloadSize, uint dstBase, uint expectedOutSize) {
    if (payloadSize < 16u) return 101u;

    uint tokenCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 0u);
    uint literalCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 4u);
    uint matchCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 8u);
    uint extraLenBytes = cyfold::readU32Unaligned(gCompressed, payloadOff + 12u);

    uint offsetBytes = 0u;
    if (!cyfold::fastStreamsFit(payloadSize, tokenCount, literalCount, matchCount, extraLenBytes, offsetBytes)) {
        return 102u;
    }

    uint offsetsPtr = payloadOff + 16u;
    uint tokensPtr = offsetsPtr + offsetBytes;
    uint extraPtr = tokensPtr + tokenCount;
    uint litPtr = extraPtr + extraLenBytes;

    cyfold::CachedByteReader tokReader = cyfold::CachedByteReader();
    cyfold::CachedByteReader extReader = cyfold::CachedByteReader();
    cyfold::CachedByteReader litReader = cyfold::CachedByteReader();

    uint pos = 0u;
    uint curWord = 0u;
    uint litCursor = 0u;
    uint matchCursor = 0u;
    uint extraCursor = 0u;

    for (uint t = 0u; t < tokenCount; ++t) {
        uint token = tokReader.readByte(gCompressed, tokensPtr + t);
        uint litLen = token >> 4u;
        uint matchCode = token & 0x0Fu;

        if (litLen == 15u) {
            for (;;) {
                if (extraCursor >= extraLenBytes) return 103u;
                uint b = extReader.readByte(gCompressed, extraPtr + extraCursor);
                extraCursor += 1u;
                litLen += b;
                if (litLen > expectedOutSize) return 104u;
                if (b < 255u) break;
            }
        }

        if (litLen > literalCount - litCursor || litLen > expectedOutSize - pos) return 105u;

        uint remLit = litLen;
        while (remLit > 0u && (pos & 3u) != 0u) {
            uint b = litReader.readByte(gCompressed, litPtr + litCursor);
            litCursor += 1u;
            uint lane = pos & 3u;
            curWord |= (b << (lane * 8u));
            if (lane == 3u) {
                uint wIdx = pos >> 2u;
                s_ring[wIdx & 4095u] = curWord;
                gOutput.Store(dstBase + (pos & ~3u), curWord);
                curWord = 0u;
            }
            pos += 1u;
            remLit -= 1u;
        }
        while (remLit >= 4u) {
            uint w = cyfold::readU32Unaligned(gCompressed, litPtr + litCursor);
            uint wIdx = pos >> 2u;
            s_ring[wIdx & 4095u] = w;
            gOutput.Store(dstBase + pos, w);
            pos += 4u;
            litCursor += 4u;
            remLit -= 4u;
        }
        while (remLit > 0u) {
            uint b = litReader.readByte(gCompressed, litPtr + litCursor);
            litCursor += 1u;
            uint lane = pos & 3u;
            curWord |= (b << (lane * 8u));
            if (lane == 3u) {
                uint wIdx = pos >> 2u;
                s_ring[wIdx & 4095u] = curWord;
                gOutput.Store(dstBase + (pos & ~3u), curWord);
                curWord = 0u;
            }
            pos += 1u;
            remLit -= 1u;
        }

        if (matchCode == 0u) continue;

        uint matchLen = matchCode + 3u;
        if (matchCode == 15u) {
            for (;;) {
                if (extraCursor >= extraLenBytes) return 106u;
                uint b = extReader.readByte(gCompressed, extraPtr + extraCursor);
                extraCursor += 1u;
                matchLen += b;
                if (matchLen > expectedOutSize) return 107u;
                if (b < 255u) break;
            }
        }

        if (matchCursor >= matchCount) return 108u;
        uint offset = cyfold::readU16(gCompressed, offsetsPtr + matchCursor * 2u);
        matchCursor += 1u;

        if (offset == 0u || offset > pos) return 109u;
        if (matchLen > expectedOutSize - pos) return 110u;

        if (offset == 1u) {
            uint fillByte = readBackByteFast(dstBase, pos - 1u, pos, curWord);
            uint remM = matchLen;
            while (remM > 0u && (pos & 3u) != 0u) {
                uint lane = pos & 3u;
                curWord |= (fillByte << (lane * 8u));
                if (lane == 3u) {
                    uint wIdx = pos >> 2u;
                    s_ring[wIdx & 4095u] = curWord;
                    gOutput.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remM -= 1u;
            }
            uint fillWord = fillByte | (fillByte << 8u) | (fillByte << 16u) | (fillByte << 24u);
            while (remM >= 4u) {
                uint wIdx = pos >> 2u;
                s_ring[wIdx & 4095u] = fillWord;
                gOutput.Store(dstBase + pos, fillWord);
                pos += 4u;
                remM -= 4u;
            }
            while (remM > 0u) {
                uint lane = pos & 3u;
                curWord |= (fillByte << (lane * 8u));
                if (lane == 3u) {
                    uint wIdx = pos >> 2u;
                    s_ring[wIdx & 4095u] = curWord;
                    gOutput.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remM -= 1u;
            }
        } else if (offset >= 4u) {
            uint remM = matchLen;
            while (remM > 0u && (pos & 3u) != 0u) {
                uint b = readBackByteFast(dstBase, pos - offset, pos, curWord);
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    uint wIdx = pos >> 2u;
                    s_ring[wIdx & 4095u] = curWord;
                    gOutput.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remM -= 1u;
            }
            uint srcPos = pos - offset;
            while (remM >= 4u) {
                uint w = readBackWordUnalignedFast(dstBase, srcPos, pos);
                uint wIdx = pos >> 2u;
                s_ring[wIdx & 4095u] = w;
                gOutput.Store(dstBase + pos, w);
                srcPos += 4u;
                pos += 4u;
                remM -= 4u;
            }
            while (remM > 0u) {
                uint b = readBackByteFast(dstBase, pos - offset, pos, curWord);
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    uint wIdx = pos >> 2u;
                    s_ring[wIdx & 4095u] = curWord;
                    gOutput.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remM -= 1u;
            }
        } else {
            for (uint k = 0u; k < matchLen; ++k) {
                uint b = readBackByteFast(dstBase, pos - offset, pos, curWord);
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    uint wIdx = pos >> 2u;
                    s_ring[wIdx & 4095u] = curWord;
                    gOutput.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
            }
        }
    }

    if ((pos & 3u) != 0u) {
        gOutput.Store(dstBase + (pos & ~3u), curWord);
    }

    if (pos != expectedOutSize || litCursor != literalCount ||
        matchCursor != matchCount || extraCursor != extraLenBytes) {
        return 111u;
    }
    return 0u;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csDecodeFast(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = localId.x;
    uint errCount = 0u;
    uint errStride = 0u;
    gErrorFlags.GetDimensions(errCount, errStride);

    uint blockIdx = 0u;
    if (!cyfold::resolveBlockIndex(gDispatch, groupId.x, errCount, blockIdx)) return;

    uint err = cyfold::checkDirectoryEntry(
        gDispatch, cyfold::bufferBytes(gCompressed), cyfold::bufferBytesRW(gOutput), blockIdx);
    if (err == 0u) err = cyfold::checkFrameVersion(gCompressed, gDispatch.frameByteSize, 1u);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdFast, mode)) return; // routed to another shader

    err = cyfold::validateBlockRanges(gDispatch, desc);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    if (mode == cyfold::gpu::kBlockModeStoredRaw) {
        if (desc.compressedSize != desc.uncompressedSize) {
            if (tid == 0u) gErrorFlags[blockIdx] = 2u;
            return;
        }
        cyfold::copyRawFromCompressed(
            gCompressed, desc.compressedOffsetLo,
            gOutput, desc.uncompressedOffsetLo,
            desc.uncompressedSize, tid);
        if (tid == 0u) gErrorFlags[blockIdx] = 0u;
        return;
    }

    // mode == kBlockModeFast
    if (tid == 0u) {
        gErrorFlags[blockIdx] = decodeFastWithRingCache(
            desc.compressedOffsetLo, desc.compressedSize,
            desc.uncompressedOffsetLo, desc.uncompressedSize);
    }
}
