// CyFold GPU Compute Decoder — Balanced Profile (32-Way rANS via Vulkan Subgroups + 16 KB Ring-Cached LZ77)
// Total shared memory: ~21.6 KB (< 32 KB Vulkan 1.3 spec guaranteed minimum).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

groupshared uint s_slotToSym[1024]; // 4 KB
groupshared uint s_symFreqCdf[256]; // 1 KB
groupshared uint s_ring[4096];      // 16 KB LZ back-reference ring cache
groupshared uint s_laneWordOff[32];
groupshared uint s_laneWordEnd[32];
groupshared uint s_laneBytes[32];
groupshared uint s_sharedErr;

uint loadRingOrVramWord(RWByteAddressBuffer dstBuf, uint dstBase, uint wordIdx, uint curPos) {
    uint backBytes = curPos - (wordIdx * 4u);
    if (backBytes < 16380u) {
        return s_ring[wordIdx & 4095u];
    }
    return dstBuf.Load(dstBase + wordIdx * 4u);
}

uint readBackByteRing(RWByteAddressBuffer dstBuf, uint dstBase, uint backPos, uint curPos, uint curWord) {
    uint aligned = backPos & ~3u;
    uint word = (aligned == (curPos & ~3u))
                    ? curWord
                    : loadRingOrVramWord(dstBuf, dstBase, aligned >> 2u, curPos);
    return (word >> ((backPos & 3u) * 8u)) & 0xFFu;
}

uint readBackWordRing(RWByteAddressBuffer dstBuf, uint dstBase, uint srcPos, uint curPos) {
    uint wIdx = srcPos >> 2u;
    uint rem = srcPos & 3u;
    uint w0 = loadRingOrVramWord(dstBuf, dstBase, wIdx, curPos);
    if (rem == 0u) return w0;
    uint w1 = loadRingOrVramWord(dstBuf, dstBase, wIdx + 1u, curPos);
    uint shift = rem * 8u;
    return (w0 >> shift) | (w1 << (32u - shift));
}

uint decodeRans32Substream(uint subOff, uint subSize, uint dstScratchOff, uint expectedSymbols, uint tid) {
    if (tid == 0u) s_sharedErr = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (subSize < 16u) {
        if (tid == 0u) s_sharedErr = 201u;
        GroupMemoryBarrierWithGroupSync();
        return s_sharedErr;
    }

    uint symbolCount = cyfold::readU32Unaligned(gCompressed, subOff + 0u);
    uint streamBytes = cyfold::readU32Unaligned(gCompressed, subOff + 4u);
    uint activeCount = cyfold::readU32Unaligned(gCompressed, subOff + 8u);
    uint flags = cyfold::readU32Unaligned(gCompressed, subOff + 12u);

    if (symbolCount != expectedSymbols) {
        if (tid == 0u) s_sharedErr = 202u;
        GroupMemoryBarrierWithGroupSync();
        return s_sharedErr;
    }
    if (symbolCount == 0u) return 0u;

    if ((flags & cyfold::gpu::kRansFlagRaw) != 0u) {
        if (16u + symbolCount > subSize) {
            if (tid == 0u) s_sharedErr = 203u;
            GroupMemoryBarrierWithGroupSync();
            return s_sharedErr;
        }
        cyfold::copyRawFromCompressed(gCompressed, subOff + 16u, gScratch, dstScratchOff, symbolCount, tid);
        GroupMemoryBarrierWithGroupSync();
        return 0u;
    }

    if ((flags & cyfold::gpu::kRansFlagSingleSymbol) != 0u) {
        if (activeCount != 1u || subSize < 20u) {
            if (tid == 0u) s_sharedErr = 204u;
            GroupMemoryBarrierWithGroupSync();
            return s_sharedErr;
        }
        uint entry = cyfold::readU32Unaligned(gCompressed, subOff + 16u);
        uint sym = entry & 0xFFu;
        if ((entry >> 8u) != cyfold::gpu::kRansProbScale) {
            if (tid == 0u) s_sharedErr = 205u;
            GroupMemoryBarrierWithGroupSync();
            return s_sharedErr;
        }
        uint fillWord = sym | (sym << 8u) | (sym << 16u) | (sym << 24u);
        uint words = (symbolCount + 3u) >> 2u;
        for (uint w = tid; w < words; w += 32u) {
            gScratch.Store(dstScratchOff + w * 4u, fillWord);
        }
        GroupMemoryBarrierWithGroupSync();
        return 0u;
    }

    if (activeCount < 2u || activeCount > 256u) {
        if (tid == 0u) s_sharedErr = 206u;
        GroupMemoryBarrierWithGroupSync();
        return s_sharedErr;
    }

    uint tableOff = subOff + 16u;
    uint statesOff = tableOff + activeCount * 4u;
    uint countsOff = statesOff + 128u;
    uint wordsOff = countsOff + 64u;

    if (wordsOff - subOff > subSize || streamBytes > subSize - (wordsOff - subOff) || (streamBytes & 1u) != 0u) {
        if (tid == 0u) s_sharedErr = 207u;
        GroupMemoryBarrierWithGroupSync();
        return s_sharedErr;
    }

    for (uint i = tid; i < 1024u; i += 32u) s_slotToSym[i] = 0u;
    for (uint i = tid; i < 256u; i += 32u) s_symFreqCdf[i] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        uint cdf = 0u;
        int prevSym = -1;
        for (uint i = 0u; i < activeCount; ++i) {
            uint entry = cyfold::readU32Unaligned(gCompressed, tableOff + i * 4u);
            uint sym = entry & 0xFFu;
            uint freq = entry >> 8u;
            if (int(sym) <= prevSym || freq == 0u || freq >= 4096u || cdf + freq > 4096u) {
                s_sharedErr = 208u;
                break;
            }
            s_symFreqCdf[sym] = freq | (cdf << 16u);
            for (uint slot = cdf; slot < cdf + freq; ++slot) {
                s_slotToSym[slot >> 2u] |= (sym << ((slot & 3u) * 8u));
            }
            cdf += freq;
            prevSym = int(sym);
        }
        if (s_sharedErr == 0u && cdf != 4096u) s_sharedErr = 209u;
        if (s_sharedErr == 0u) {
            uint totalWords = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                uint wcount = cyfold::readU16(gCompressed, countsOff + l * 2u);
                s_laneWordOff[l] = totalWords;
                s_laneWordEnd[l] = totalWords + wcount;
                totalWords += wcount;
            }
            if (totalWords * 2u != streamBytes) s_sharedErr = 210u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (s_sharedErr != 0u) return s_sharedErr;

    uint state = cyfold::readU32Unaligned(gCompressed, statesOff + tid * 4u);
    uint cursor = s_laneWordOff[tid];
    uint endCur = s_laneWordEnd[tid];
    uint laneErr = (state < cyfold::gpu::kRansStateLowerBound) ? 211u : 0u;

    uint fullRounds = symbolCount >> 5u;
    uint rem = symbolCount & 31u;
    bool useWaveShuffle = (WaveGetLaneCount() >= 32u);
    uint packLaneBase = (tid & 7u) * 4u;

    for (uint r = 0u; r < fullRounds; ++r) {
        uint sym = 0u;
        if (laneErr == 0u) {
            uint slot = state & 4095u;
            sym = (s_slotToSym[slot >> 2u] >> ((slot & 3u) * 8u)) & 0xFFu;
            uint fc = s_symFreqCdf[sym];
            uint freq = fc & 0xFFFFu;
            uint cdf = fc >> 16u;
            state = freq * (state >> 12u) + (slot - cdf);
            if (state < cyfold::gpu::kRansStateLowerBound) {
                if (cursor >= endCur) { laneErr = 212u; }
                else {
                    uint w = cyfold::readU16(gCompressed, wordsOff + cursor * 2u);
                    cursor += 1u;
                    state = (state << 16u) | w;
                }
            }
        }

        if (useWaveShuffle) {
            // Barrier-free Vulkan Subgroup pack across 32 lanes!
            uint b0 = WaveReadLaneAt(sym, packLaneBase + 0u);
            uint b1 = WaveReadLaneAt(sym, packLaneBase + 1u);
            uint b2 = WaveReadLaneAt(sym, packLaneBase + 2u);
            uint b3 = WaveReadLaneAt(sym, packLaneBase + 3u);
            if (tid < 8u) {
                gScratch.Store(dstScratchOff + r * 32u + tid * 4u,
                               b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
            }
        } else {
            s_laneBytes[tid] = sym;
            GroupMemoryBarrierWithGroupSync();
            if (tid < 8u) {
                uint packed = s_laneBytes[tid * 4u + 0u] | (s_laneBytes[tid * 4u + 1u] << 8u) |
                              (s_laneBytes[tid * 4u + 2u] << 16u) | (s_laneBytes[tid * 4u + 3u] << 24u);
                gScratch.Store(dstScratchOff + r * 32u + tid * 4u, packed);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (rem > 0u) {
        uint sym = 0u;
        if (tid < rem && laneErr == 0u) {
            uint slot = state & 4095u;
            sym = (s_slotToSym[slot >> 2u] >> ((slot & 3u) * 8u)) & 0xFFu;
            uint fc = s_symFreqCdf[sym];
            uint freq = fc & 0xFFFFu;
            uint cdf = fc >> 16u;
            state = freq * (state >> 12u) + (slot - cdf);
            if (state < cyfold::gpu::kRansStateLowerBound) {
                if (cursor >= endCur) { laneErr = 213u; }
                else {
                    uint w = cyfold::readU16(gCompressed, wordsOff + cursor * 2u);
                    cursor += 1u;
                    state = (state << 16u) | w;
                }
            }
        }
        s_laneBytes[tid] = sym;
        GroupMemoryBarrierWithGroupSync();
        uint tailWords = (rem + 3u) >> 2u;
        if (tid < tailWords) {
            uint packed = s_laneBytes[tid * 4u + 0u] | (s_laneBytes[tid * 4u + 1u] << 8u) |
                          (s_laneBytes[tid * 4u + 2u] << 16u) | (s_laneBytes[tid * 4u + 3u] << 24u);
            gScratch.Store(dstScratchOff + fullRounds * 32u + tid * 4u, packed);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (laneErr == 0u && (cursor != endCur || state != cyfold::gpu::kRansStateLowerBound)) laneErr = 214u;
    if (laneErr != 0u) InterlockedMax(s_sharedErr, laneErr);
    GroupMemoryBarrierWithGroupSync();
    return s_sharedErr;
}

uint decodeBalancedPayload(
    uint payloadOff,
    uint payloadSize,
    uint scratchBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint expectedOutSize,
    uint tid) {
    if (payloadSize < 48u) return 301u;

    uint seqCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 0u);
    uint litCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 4u);
    uint trailingLitLen = cyfold::readU32Unaligned(gCompressed, payloadOff + 8u);
    uint extraSize = cyfold::readU32Unaligned(gCompressed, payloadOff + 12u);

    uint offLit = cyfold::readU32Unaligned(gCompressed, payloadOff + 16u);
    uint szLit = cyfold::readU32Unaligned(gCompressed, payloadOff + 20u);
    uint offLL = cyfold::readU32Unaligned(gCompressed, payloadOff + 24u);
    uint szLL = cyfold::readU32Unaligned(gCompressed, payloadOff + 28u);
    uint offML = cyfold::readU32Unaligned(gCompressed, payloadOff + 32u);
    uint szML = cyfold::readU32Unaligned(gCompressed, payloadOff + 36u);
    uint offOC = cyfold::readU32Unaligned(gCompressed, payloadOff + 40u);
    uint szOC = cyfold::readU32Unaligned(gCompressed, payloadOff + 44u);

    if (litCount > expectedOutSize || trailingLitLen > litCount || seqCount > expectedOutSize) return 302u;
    if (offLit < 48u || offLit + szLit > payloadSize ||
        offLL < 48u || offLL + szLL > payloadSize ||
        offML < 48u || offML + szML > payloadSize ||
        offOC < 48u || offOC + szOC > payloadSize) return 303u;
    uint offExtra = offOC + cyfold::alignUp4(szOC);
    if (offExtra + extraSize > payloadSize) return 304u;

    uint scLit = scratchBase + 0u;
    uint scLL = scratchBase + 65536u;
    uint scML = scratchBase + 131072u;
    uint scOC = scratchBase + 196608u;

    uint err = decodeRans32Substream(payloadOff + offLit, szLit, scLit, litCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(payloadOff + offLL, szLL, scLL, seqCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(payloadOff + offML, szML, scML, seqCount, tid);
    if (err != 0u) return err;
    err = decodeRans32Substream(payloadOff + offOC, szOC, scOC, seqCount, tid);
    if (err != 0u) return err;

    // Reconstruct LZ77 output on lane 0 with 16 KB shared-memory ring cache + word-cached stream readers!
    if (tid == 0u) {
        cyfold::CachedByteReaderRW litR = cyfold::CachedByteReaderRW();
        cyfold::CachedByteReaderRW llR = cyfold::CachedByteReaderRW();
        cyfold::CachedByteReaderRW mlR = cyfold::CachedByteReaderRW();
        cyfold::CachedByteReaderRW ocR = cyfold::CachedByteReaderRW();

        uint pos = 0u;
        uint curWord = 0u;
        uint litCursor = 0u;
        uint extraCursor = 0u;
        uint extraBase = payloadOff + offExtra;
        uint rep0 = 1u, rep1 = 4u, rep2 = 8u;
        uint lzErr = 0u;

        for (uint s = 0u; s < seqCount; ++s) {
            uint litLen = llR.readByte(gScratch, scLL + s);
            if (litLen == 255u) {
                if (extraCursor + 2u > extraSize) { lzErr = 305u; break; }
                litLen = 255u + cyfold::readU16(gCompressed, extraBase + extraCursor);
                extraCursor += 2u;
            }
            if (litLen > litCount - litCursor || litLen > expectedOutSize - pos) { lzErr = 306u; break; }

            uint remLit = litLen;
            while (remLit > 0u && (pos & 3u) != 0u) {
                uint b = litR.readByte(gScratch, scLit + litCursor);
                litCursor += 1u;
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    s_ring[(pos >> 2u) & 4095u] = curWord;
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remLit -= 1u;
            }
            while (remLit >= 4u) {
                uint w = cyfold::readU32RW(gScratch, scLit + litCursor);
                s_ring[(pos >> 2u) & 4095u] = w;
                dstBuf.Store(dstBase + pos, w);
                pos += 4u;
                litCursor += 4u;
                remLit -= 4u;
            }
            while (remLit > 0u) {
                uint b = litR.readByte(gScratch, scLit + litCursor);
                litCursor += 1u;
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) {
                    s_ring[(pos >> 2u) & 4095u] = curWord;
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                    curWord = 0u;
                }
                pos += 1u;
                remLit -= 1u;
            }

            uint mlCode = mlR.readByte(gScratch, scML + s);
            uint matchLen = mlCode + 3u;
            if (mlCode == 255u) {
                if (extraCursor + 2u > extraSize) { lzErr = 307u; break; }
                matchLen = 258u + cyfold::readU16(gCompressed, extraBase + extraCursor);
                extraCursor += 2u;
            }

            uint oc = ocR.readByte(gScratch, scOC + s);
            uint offset = 0u;
            if (oc == 0u) { offset = rep0; }
            else if (oc == 1u) { offset = rep1; uint tmp = rep0; rep0 = rep1; rep1 = tmp; }
            else if (oc == 2u) { offset = rep2; rep2 = rep1; rep1 = rep0; rep0 = offset; }
            else if (oc <= 194u) { offset = oc - 2u; rep2 = rep1; rep1 = rep0; rep0 = offset; }
            else if (oc <= 254u) {
                if (extraCursor + 1u > extraSize) { lzErr = 308u; break; }
                offset = 193u + ((oc - 195u) << 8u) + cyfold::readU8(gCompressed, extraBase + extraCursor);
                extraCursor += 1u;
                rep2 = rep1; rep1 = rep0; rep0 = offset;
            } else {
                if (extraCursor + 2u > extraSize) { lzErr = 309u; break; }
                offset = cyfold::readU16(gCompressed, extraBase + extraCursor);
                extraCursor += 2u;
                rep2 = rep1; rep1 = rep0; rep0 = offset;
            }

            if (offset == 0u || offset > pos) { lzErr = 310u; break; }
            if (matchLen > expectedOutSize - pos) { lzErr = 311u; break; }

            if (offset == 1u) {
                uint fillByte = readBackByteRing(dstBuf, dstBase, pos - 1u, pos, curWord);
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint lane = pos & 3u;
                    curWord |= (fillByte << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
                uint fillWord = fillByte | (fillByte << 8u) | (fillByte << 16u) | (fillByte << 24u);
                while (remM >= 4u) {
                    s_ring[(pos >> 2u) & 4095u] = fillWord;
                    dstBuf.Store(dstBase + pos, fillWord);
                    pos += 4u;
                    remM -= 4u;
                }
                while (remM > 0u) {
                    uint lane = pos & 3u;
                    curWord |= (fillByte << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
            } else if (offset >= 4u) {
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
                uint srcPos = pos - offset;
                while (remM >= 4u) {
                    uint w = readBackWordRing(dstBuf, dstBase, srcPos, pos);
                    s_ring[(pos >> 2u) & 4095u] = w;
                    dstBuf.Store(dstBase + pos, w);
                    srcPos += 4u;
                    pos += 4u;
                    remM -= 4u;
                }
                while (remM > 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                    remM -= 1u;
                }
            } else {
                for (uint k = 0u; k < matchLen; ++k) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        s_ring[(pos >> 2u) & 4095u] = curWord;
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                }
            }
        }

        if (lzErr == 0u) {
            if (trailingLitLen > litCount - litCursor || trailingLitLen > expectedOutSize - pos) {
                lzErr = 312u;
            } else {
                for (uint k = 0u; k < trailingLitLen; ++k) {
                    uint b = litR.readByte(gScratch, scLit + litCursor + k);
                    uint lane = pos & 3u;
                    curWord |= (b << (lane * 8u));
                    if (lane == 3u) {
                        dstBuf.Store(dstBase + (pos & ~3u), curWord);
                        curWord = 0u;
                    }
                    pos += 1u;
                }
                litCursor += trailingLitLen;
                if ((pos & 3u) != 0u) {
                    dstBuf.Store(dstBase + (pos & ~3u), curWord);
                }
                if (pos != expectedOutSize || litCursor != litCount || extraCursor != extraSize) {
                    lzErr = 313u;
                }
            }
        }
        s_sharedErr = lzErr;
    }

    GroupMemoryBarrierWithGroupSync();
    return s_sharedErr;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csDecodeRans32(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint blockIdx = gDispatch.firstBlockIndex + groupId.x;
    if (blockIdx >= gDispatch.blockCount) return;

    uint tid = localId.x;
    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);

    if (desc.compressedOffsetLo + desc.compressedSize > gDispatch.frameByteSize ||
        desc.uncompressedOffsetLo + desc.uncompressedSize > gDispatch.outputByteSize) {
        if (tid == 0u) gErrorFlags[blockIdx] = 1u;
        return;
    }

    if (mode == cyfold::gpu::kBlockModeStoredRaw) {
        cyfold::copyRawFromCompressed(
            gCompressed, desc.compressedOffsetLo,
            gOutput, desc.uncompressedOffsetLo,
            desc.uncompressedSize, tid);
        if (tid == 0u) gErrorFlags[blockIdx] = 0u;
        return;
    }

    if (mode == cyfold::gpu::kBlockModeFast) {
        if (tid == 0u) {
            gErrorFlags[blockIdx] = cyfold::decodeFastPayload(
                gCompressed, desc.compressedOffsetLo, desc.compressedSize,
                gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize);
        }
        return;
    }

    if (mode == cyfold::gpu::kBlockModeBalanced) {
        uint scratchBase = groupId.x * gDispatch.scratchStrideBytes;
        uint err = decodeBalancedPayload(
            desc.compressedOffsetLo, desc.compressedSize,
            scratchBase, gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    if (tid == 0u) gErrorFlags[blockIdx] = 4u;
}
