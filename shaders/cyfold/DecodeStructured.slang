// CyFold GPU Compute Decoder — Structured Profile (Inner Decode + ByteUnshuffle + BitPackRle + UnDeltaZigZag)
// Uses 32-lane parallel rANS32 + parallel ByteUnshuffle + pure 32-bit arithmetic (no shaderInt64 required).

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

groupshared uint s_slotToSym[1024];
groupshared uint s_symFreqCdf[256];
groupshared uint s_ring[4096];
groupshared uint s_laneWordOff[32];
groupshared uint s_laneWordEnd[32];
groupshared uint s_laneBytes[32];
groupshared uint s_sharedErr;

uint loadRingOrVramWord(RWByteAddressBuffer dstBuf, uint dstBase, uint wordIdx, uint curPos) {
    uint backBytes = curPos - (wordIdx * 4u);
    if (backBytes < 16380u) return s_ring[wordIdx & 4095u];
    return dstBuf.Load(dstBase + wordIdx * 4u);
}

uint readBackByteRing(RWByteAddressBuffer dstBuf, uint dstBase, uint backPos, uint curPos, uint curWord) {
    uint aligned = backPos & ~3u;
    uint word = (aligned == (curPos & ~3u)) ? curWord : loadRingOrVramWord(dstBuf, dstBase, aligned >> 2u, curPos);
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

// Note: uses scratch slots [65536..262143] for rANS sub-streams and writes decoded inner result to dstScratchOff.
// When inner is Balanced, we store rANS streams into gOutput temporarily? NO: keep gOutput untouched!
// Wait: we have 256 KB scratch = 4 x 64 KB slots, and literals/litLen/matchLen/offsetCodes fit inside slots 0..3.
// For Structured, we decode Balanced directly into gOutput first (if no filter) or decode into scratch safely!
// Even cleaner: Balanced LZ reads literals/LL/ML/OC from scratch[0..262143] and writes directly to gOutput,
// then inverse filters ping-pong between gOutput and scratch[0]! ZERO extra memory!
uint decodeBalancedInto(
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
                if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                pos += 1u; remLit -= 1u;
            }
            while (remLit >= 4u) {
                uint w = cyfold::readU32RW(gScratch, scLit + litCursor);
                s_ring[(pos >> 2u) & 4095u] = w; dstBuf.Store(dstBase + pos, w);
                pos += 4u; litCursor += 4u; remLit -= 4u;
            }
            while (remLit > 0u) {
                uint b = litR.readByte(gScratch, scLit + litCursor);
                litCursor += 1u;
                uint lane = pos & 3u;
                curWord |= (b << (lane * 8u));
                if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                pos += 1u; remLit -= 1u;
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
                uint fb = readBackByteRing(dstBuf, dstBase, pos - 1u, pos, curWord);
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint lane = pos & 3u; curWord |= (fb << (lane * 8u));
                    if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                    pos += 1u; remM -= 1u;
                }
                uint fw = fb | (fb << 8u) | (fb << 16u) | (fb << 24u);
                while (remM >= 4u) { s_ring[(pos >> 2u) & 4095u] = fw; dstBuf.Store(dstBase + pos, fw); pos += 4u; remM -= 4u; }
                while (remM > 0u) {
                    uint lane = pos & 3u; curWord |= (fb << (lane * 8u));
                    if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                    pos += 1u; remM -= 1u;
                }
            } else if (offset >= 4u) {
                uint remM = matchLen;
                while (remM > 0u && (pos & 3u) != 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u; curWord |= (b << (lane * 8u));
                    if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                    pos += 1u; remM -= 1u;
                }
                uint srcPos = pos - offset;
                while (remM >= 4u) {
                    uint w = readBackWordRing(dstBuf, dstBase, srcPos, pos);
                    s_ring[(pos >> 2u) & 4095u] = w; dstBuf.Store(dstBase + pos, w);
                    srcPos += 4u; pos += 4u; remM -= 4u;
                }
                while (remM > 0u) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u; curWord |= (b << (lane * 8u));
                    if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                    pos += 1u; remM -= 1u;
                }
            } else {
                for (uint k = 0u; k < matchLen; ++k) {
                    uint b = readBackByteRing(dstBuf, dstBase, pos - offset, pos, curWord);
                    uint lane = pos & 3u; curWord |= (b << (lane * 8u));
                    if (lane == 3u) { s_ring[(pos >> 2u) & 4095u] = curWord; dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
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
                    uint lane = pos & 3u; curWord |= (b << (lane * 8u));
                    if (lane == 3u) { dstBuf.Store(dstBase + (pos & ~3u), curWord); curWord = 0u; }
                    pos += 1u;
                }
                litCursor += trailingLitLen;
                if ((pos & 3u) != 0u) dstBuf.Store(dstBase + (pos & ~3u), curWord);
                if (pos != expectedOutSize || litCursor != litCount || extraCursor != extraSize) lzErr = 313u;
            }
        }
        s_sharedErr = lzErr;
    }
    GroupMemoryBarrierWithGroupSync();
    return s_sharedErr;
}

// Parallel 32-lane ByteUnshuffle: srcBuf[srcBase..] -> dstBuf[dstBase..].
void parallelByteUnshuffle(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint byteSize,
    uint stride,
    uint tid) {
    uint count = byteSize / stride;
    uint aligned = count * stride;
    uint wordCount = (byteSize + 3u) >> 2u;

    for (uint w = tid; w < wordCount; w += 32u) {
        uint outWord = 0u;
        uint baseByte = w * 4u;
        for (uint k = 0u; k < 4u; ++k) {
            uint pos = baseByte + k;
            if (pos >= byteSize) {
                break;
            }
            uint b = 0u;
            if (pos < aligned) {
                uint elemIdx = pos / stride;
                uint plane = pos - elemIdx * stride;
                b = cyfold::readU8RW(srcBuf, srcBase + plane * count + elemIdx);
            } else {
                b = cyfold::readU8RW(srcBuf, srcBase + pos);
            }
            outWord |= (b << (k * 8u));
        }
        dstBuf.Store(dstBase + w * 4u, outWord);
    }
    GroupMemoryBarrierWithGroupSync();
}

// Lane 0 BitPackRle decode: srcBuf[srcBase..srcBase+srcSize) -> dstBuf[dstBase..dstBase+dstSize).
uint decodeBitPackRleLane0(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    uint srcSize,
    uint stride,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint dstSize) {
    uint elemCount = dstSize / stride;
    uint tailBytes = dstSize - elemCount * stride;
    uint maxBw = stride * 8u;

    cyfold::WordStreamWriter writer = cyfold::WordStreamWriter(dstBase);
    uint inPos = 0u;
    uint idx = 0u;

    while (idx < elemCount) {
        if (inPos >= srcSize) return 401u;
        uint ctrl = cyfold::readU8RW(srcBuf, srcBase + inPos);
        inPos += 1u;
        uint groupLen = min(32u, elemCount - idx);

        if (ctrl == 0x80u) {
            if (inPos + stride > srcSize) return 402u;
            uint val = (stride == 2u) ? cyfold::readU16RW(srcBuf, srcBase + inPos)
                                      : cyfold::readU32RW(srcBuf, srcBase + inPos);
            inPos += stride;
            for (uint g = 0u; g < groupLen; ++g) {
                writer.writeByte(dstBuf, val & 0xFFu);
                writer.writeByte(dstBuf, (val >> 8u) & 0xFFu);
                if (stride == 4u) {
                    writer.writeByte(dstBuf, (val >> 16u) & 0xFFu);
                    writer.writeByte(dstBuf, (val >> 24u) & 0xFFu);
                }
            }
        } else {
            uint bw = ctrl;
            if (bw > maxBw) return 403u;
            uint packedBytes = (groupLen * bw + 7u) >> 3u;
            if (inPos + packedBytes > srcSize) return 404u;

            uint readEnd = inPos + packedBytes;
            // Pure 32-bit bit reader (handles bw up to 32 without 64-bit integers!)
            uint bitPos = 0u;
            for (uint g = 0u; g < groupLen; ++g) {
                uint val = 0u;
                for (uint b = 0u; b < bw; ++b) {
                    uint absBit = bitPos + b;
                    uint byteVal = cyfold::readU8RW(srcBuf, srcBase + inPos + (absBit >> 3u));
                    uint bitVal = (byteVal >> (absBit & 7u)) & 1u;
                    val |= (bitVal << b);
                }
                bitPos += bw;
                writer.writeByte(dstBuf, val & 0xFFu);
                writer.writeByte(dstBuf, (val >> 8u) & 0xFFu);
                if (stride == 4u) {
                    writer.writeByte(dstBuf, (val >> 16u) & 0xFFu);
                    writer.writeByte(dstBuf, (val >> 24u) & 0xFFu);
                }
            }
            inPos = readEnd;
        }
        idx += groupLen;
    }

    if (inPos + tailBytes != srcSize) return 405u;
    for (uint k = 0u; k < tailBytes; ++k) {
        writer.writeByte(dstBuf, cyfold::readU8RW(srcBuf, srcBase + inPos + k));
    }
    writer.flush(dstBuf);
    return (writer.pos == dstSize) ? 0u : 406u;
}

// Lane 0 DeltaZigZag decode (supports stride 2, 4, 8, 16 using pure 32-bit arithmetic).
void decodeDeltaZigZagLane0(
    RWByteAddressBuffer srcBuf,
    uint srcBase,
    RWByteAddressBuffer dstBuf,
    uint dstBase,
    uint byteSize,
    uint stride) {
    uint count = byteSize / stride;
    uint aligned = count * stride;
    cyfold::WordStreamWriter writer = cyfold::WordStreamWriter(dstBase);

    if (stride == 2u) {
        uint acc = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint z = cyfold::readU16RW(srcBuf, srcBase + i * 2u);
            uint diff = ((z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFu : 0u)) & 0xFFFFu;
            acc = (acc + diff) & 0xFFFFu;
            writer.writeByte(dstBuf, acc & 0xFFu);
            writer.writeByte(dstBuf, (acc >> 8u) & 0xFFu);
        }
    } else if (stride == 4u) {
        uint acc = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint z = cyfold::readU32RW(srcBuf, srcBase + i * 4u);
            uint diff = (z >> 1u) ^ ((z & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc += diff;
            dstBuf.Store(dstBase + i * 4u, acc);
        }
        writer.pos = aligned;
    } else if (stride == 8u) {
        uint accLo = 0u;
        uint accHi = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint zLo = cyfold::readU32RW(srcBuf, srcBase + i * 8u);
            uint zHi = cyfold::readU32RW(srcBuf, srcBase + i * 8u + 4u);
            uint mask = ((zLo & 1u) != 0u) ? 0xFFFFFFFFu : 0u;
            uint diffLo = ((zLo >> 1u) | (zHi << 31u)) ^ mask;
            uint diffHi = (zHi >> 1u) ^ mask;
            uint newLo = accLo + diffLo;
            uint carry = (newLo < accLo) ? 1u : 0u;
            accHi = accHi + diffHi + carry;
            accLo = newLo;
            dstBuf.Store(dstBase + i * 8u, accLo);
            dstBuf.Store(dstBase + i * 8u + 4u, accHi);
        }
        writer.pos = aligned;
    } else if (stride == 16u) {
        uint acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        for (uint i = 0u; i < count; ++i) {
            uint base = srcBase + i * 16u;
            uint z0 = cyfold::readU32RW(srcBuf, base + 0u);
            uint z1 = cyfold::readU32RW(srcBuf, base + 4u);
            uint z2 = cyfold::readU32RW(srcBuf, base + 8u);
            uint z3 = cyfold::readU32RW(srcBuf, base + 12u);
            acc0 += (z0 >> 1u) ^ ((z0 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc1 += (z1 >> 1u) ^ ((z1 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc2 += (z2 >> 1u) ^ ((z2 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            acc3 += (z3 >> 1u) ^ ((z3 & 1u) != 0u ? 0xFFFFFFFFu : 0u);
            dstBuf.Store(dstBase + i * 16u + 0u, acc0);
            dstBuf.Store(dstBase + i * 16u + 4u, acc1);
            dstBuf.Store(dstBase + i * 16u + 8u, acc2);
            dstBuf.Store(dstBase + i * 16u + 12u, acc3);
        }
        writer.pos = aligned;
    }

    if (aligned < byteSize) {
        for (uint k = aligned; k < byteSize; ++k) {
            writer.writeByte(dstBuf, cyfold::readU8RW(srcBuf, srcBase + k));
        }
        writer.flush(dstBuf);
    } else if (stride == 2u) {
        writer.flush(dstBuf);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csDecodeStructured(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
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

    if (mode != cyfold::gpu::kBlockModeStructured || desc.compressedSize < 16u) {
        if (tid == 0u) gErrorFlags[blockIdx] = 5u;
        return;
    }

    uint hdrOff = desc.compressedOffsetLo;
    uint filterMask = cyfold::readU32Unaligned(gCompressed, hdrOff + 0u);
    uint stride = cyfold::readU32Unaligned(gCompressed, hdrOff + 4u);
    uint innerMode = cyfold::readU32Unaligned(gCompressed, hdrOff + 8u);
    uint filteredSize = cyfold::readU32Unaligned(gCompressed, hdrOff + 12u);

    uint innerOff = hdrOff + 16u;
    uint innerSize = desc.compressedSize - 16u;
    uint scratchBase = groupId.x * gDispatch.scratchStrideBytes;

    // Step 1: Decode inner payload into gOutput temporarily (then copy to scratch slot 0 if filtered).
    // Wait: if BitPackRle produced filteredSize > uncompressedSize, never overflow gOutput!
    // Solution: decode into gScratch slot 0 if inner is Raw/Fast; for Balanced, decode into gOutput
    // (guaranteed filteredSize <= uncompressedSize unless BitPackRle expanded, which Auto never picks).
    if (filteredSize > desc.uncompressedSize && innerMode == cyfold::gpu::kBlockModeBalanced) {
        if (tid == 0u) gErrorFlags[blockIdx] = 410u;
        return;
    }

    uint err = 0u;
    if (innerMode == cyfold::gpu::kBlockModeStoredRaw) {
        cyfold::copyRawFromCompressed(gCompressed, innerOff, gScratch, scratchBase, filteredSize, tid);
        GroupMemoryBarrierWithGroupSync();
    } else if (innerMode == cyfold::gpu::kBlockModeFast) {
        if (tid == 0u) {
            s_sharedErr = cyfold::decodeFastPayload(
                gCompressed, innerOff, innerSize, gScratch, scratchBase, filteredSize);
        }
        GroupMemoryBarrierWithGroupSync();
        err = s_sharedErr;
    } else if (innerMode == cyfold::gpu::kBlockModeBalanced) {
        err = decodeBalancedInto(
            innerOff, innerSize, scratchBase, gOutput, desc.uncompressedOffsetLo, filteredSize, tid);
        if (err == 0u && filterMask != 0u) {
            cyfold::copyWordsRW(gOutput, desc.uncompressedOffsetLo, gScratch, scratchBase, filteredSize, tid);
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        err = 411u;
    }

    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    if (filterMask == 0u) {
        if (innerMode != cyfold::gpu::kBlockModeBalanced) {
            cyfold::copyWordsRW(gScratch, scratchBase, gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
        }
        if (tid == 0u) gErrorFlags[blockIdx] = 0u;
        return;
    }

    // Current decoded data is in gScratch at curSlot (0 = scratchBase, 1 = scratchBase + 65536).
    uint curOff = scratchBase;
    uint altOff = scratchBase + 65536u;
    uint curSize = filteredSize;

    // Inverse Step A: ByteUnshuffle
    if ((filterMask & cyfold::gpu::kStructuredFilterByteShuffle) != 0u) {
        parallelByteUnshuffle(gScratch, curOff, gScratch, altOff, curSize, stride, tid);
        uint tmp = curOff; curOff = altOff; altOff = tmp;
    }

    // Inverse Step B: BitPackRle
    if ((filterMask & cyfold::gpu::kStructuredFilterBitPackRle) != 0u && (stride == 2u || stride == 4u)) {
        if (tid == 0u) {
            s_sharedErr = decodeBitPackRleLane0(
                gScratch, curOff, curSize, stride, gScratch, altOff, desc.uncompressedSize);
        }
        GroupMemoryBarrierWithGroupSync();
        if (s_sharedErr != 0u) {
            if (tid == 0u) gErrorFlags[blockIdx] = s_sharedErr;
            return;
        }
        uint tmp = curOff; curOff = altOff; altOff = tmp;
        curSize = desc.uncompressedSize;
    }

    // Inverse Step C: DeltaZigZag -> directly into gOutput!
    if ((filterMask & cyfold::gpu::kStructuredFilterDeltaZigZag) != 0u) {
        if (tid == 0u) {
            decodeDeltaZigZagLane0(
                gScratch, curOff, gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize, stride);
        }
    } else {
        cyfold::copyWordsRW(gScratch, curOff, gOutput, desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    }

    if (tid == 0u) gErrorFlags[blockIdx] = 0u;
}
