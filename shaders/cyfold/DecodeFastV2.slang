// CyFold GPU Compute Decoder — format v2 Fast profile (FastV2, docs/FormatV2.md).
// 1 workgroup (32 lanes) per independent <= 256 KiB block; owns StoredRaw + Fast blocks of v2 frames.
//
// Unlike the v1 decoder (one lane reconstructs the whole block), all 32 lanes decode every block:
//   Pass 1 (parse)  : tokens are processed 32 at a time, one per lane. FastV2 extensions are one ext8
//                     byte (+ one ext16 word on 255) per 15 nibble, so every per-token stream cursor
//                     (ext8, ext16, offset, literal, output position) is an exclusive prefix sum of
//                     lane-local values. Up to kTokensPerChunk token records land in groupshared.
//   Pass 2 (resolve): the chunk's output is produced word by word, lanes owning consecutive 32-bit
//                     words (no byte write races, balanced work even for one long match). A byte is a
//                     literal (read from the literal stream), already final (output written by an
//                     earlier step: groupshared ring or VRAM), or a match byte whose source is still
//                     being produced in this step, which is chased back through the token table
//                     (each hop moves to a strictly earlier token, so it terminates).
//
// Security: every count / offset comes from untrusted data and is validated with overflow-free 32-bit
// arithmetic (all running totals are bounded by 2^22 before they are compared); all loops are bounded;
// every barrier is reached in workgroup-uniform control flow.

import CyFoldShared;

[[vk::binding(0, 0)]] ByteAddressBuffer gCompressed;
[[vk::binding(1, 0)]] RWByteAddressBuffer gOutput;
[[vk::binding(2, 0)]] RWByteAddressBuffer gScratch;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gErrorFlags;

[[vk::push_constant]] cyfold::gpu::DispatchDesc gDispatch;

static const uint kMaxBlockBytesV2 = 262144u;
static const uint kTokensPerChunk = 512u;   // token records kept in groupshared per chunk
static const uint kWordsPerLaneStep = 2u;   // output words per lane between two barriers
static const uint kStepWords = 32u * kWordsPerLaneStep;
static const uint kRingWords = 4096u;       // 16 KiB ring of the most recent output words
static const uint kRingMask = kRingWords - 1u;

groupshared uint s_ring[kRingWords];
groupshared uint s_tokOut[kTokensPerChunk + 1u]; // output position of the token's first byte (+ sentinel)
groupshared uint s_tokMatch[kTokensPerChunk];    // output position of the token's first match byte
groupshared uint s_tokLit[kTokensPerChunk];      // literal-stream index of the token's first literal
groupshared uint s_tokOff[kTokensPerChunk];      // match offset (0 = no match)
groupshared uint s_scan[32];
groupshared uint s_flag;
groupshared uint s_carry[2];                     // resolved bytes of a word split between two chunks

// ---------------------------------------------------------------------------------------------
// Workgroup collectives (subgroup shuffles when the group is one 32-lane subgroup, else groupshared).
// Must be called in workgroup-uniform control flow.
// ---------------------------------------------------------------------------------------------
uint exclusiveScan(uint v, uint tid, bool useWave, out uint total) {
    if (useWave) {
        uint inc = v;
        for (uint d = 1u; d < 32u; d <<= 1u) {
            uint o = WaveReadLaneAt(inc, tid >= d ? tid - d : tid);
            if (tid >= d) inc += o;
        }
        total = WaveReadLaneAt(inc, 31u);
        return inc - v;
    }
    s_scan[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1u; d < 32u; d <<= 1u) {
        uint o = (tid >= d) ? s_scan[tid - d] : 0u;
        GroupMemoryBarrierWithGroupSync();
        s_scan[tid] += o;
        GroupMemoryBarrierWithGroupSync();
    }
    uint incl = s_scan[tid];
    total = s_scan[31];
    GroupMemoryBarrierWithGroupSync();
    return incl - v;
}

bool anyLane(bool b, uint tid, bool useWave) {
    if (useWave) {
        return WaveActiveAnyTrue(b);
    }
    if (tid == 0u) s_flag = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (b) InterlockedOr(s_flag, 1u);
    GroupMemoryBarrierWithGroupSync();
    bool r = s_flag != 0u;
    GroupMemoryBarrierWithGroupSync();
    return r;
}

bool groupIsOneSubgroup(uint tid) {
    return WaveActiveCountBits(true) == 32u && WaveActiveAllTrue(WaveGetLaneIndex() == tid);
}

// ---------------------------------------------------------------------------------------------
// Resolve-pass context (uniform per step)
// ---------------------------------------------------------------------------------------------
struct ResolveCtx {
    uint dstBase;       // byte offset of the block in gOutput (4-byte aligned)
    uint litPtr;        // byte offset of the literal stream in gCompressed
    uint chunkOut0;     // first output byte produced by this chunk
    uint chunkOutEnd;   // one past the last output byte produced by this chunk
    uint chunkTokens;   // token records in groupshared
    uint memLimit;      // output bytes < memLimit are final (ring / VRAM)
    uint ringLowWord;   // output words in [ringLowWord, memLimit / 4) are valid in s_ring
    uint oldCarry;      // bytes [chunkOut0 & ~3, chunkOut0) resolved by the previous chunk
};

// Final output word wi (wi < memLimit / 4).
uint loadFinalWord(ResolveCtx c, uint wi) {
    if (wi >= c.ringLowWord) return s_ring[wi & kRingMask];
    return gOutput.Load(c.dstBase + wi * 4u);
}

uint loadFinalByte(ResolveCtx c, uint p) {
    return (loadFinalWord(c, p >> 2u) >> ((p & 3u) * 8u)) & 0xFFu;
}

// Unaligned final 4 bytes [q, q + 4), q + 4 <= memLimit.
uint loadFinalWordUnaligned(ResolveCtx c, uint q) {
    uint wi = q >> 2u;
    uint rem = q & 3u;
    uint w0 = loadFinalWord(c, wi);
    if (rem == 0u) return w0;
    uint w1 = loadFinalWord(c, wi + 1u);
    uint sh = rem * 8u;
    return (w0 >> sh) | (w1 << (32u - sh));
}

// Largest k in [lo, hi) with s_tokOut[k] <= p (requires s_tokOut[lo] <= p).
uint findToken(uint p, uint lo, uint hi) {
    // Short forward probe first: consecutive words of a lane usually stay in the same token.
    [unroll]
    for (uint i = 0u; i < 2u; ++i) {
        if (lo + 1u >= hi || s_tokOut[lo + 1u] > p) return lo;
        lo += 1u;
    }
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1u;
        if (s_tokOut[mid] <= p) lo = mid; else hi = mid;
    }
    return lo;
}

// Value of output byte p of the current chunk (bytes >= chunkOutEnd read as 0).
uint resolveByte(ResolveCtx c, uint p) {
    if (p >= c.chunkOutEnd) return 0u;
    uint hi = c.chunkTokens;
    // Each hop moves to a strictly earlier token: kTokensPerChunk + 2 iterations always suffice.
    for (uint guard = 0u; guard < kTokensPerChunk + 2u; ++guard) {
        if (p < c.memLimit) return loadFinalByte(c, p);
        if (p < c.chunkOut0) return (c.oldCarry >> ((p & 3u) * 8u)) & 0xFFu;
        uint k = findToken(p, 0u, hi);
        uint ms = s_tokMatch[k];
        if (p < ms) {
            return cyfold::readU8(gCompressed, c.litPtr + s_tokLit[k] + (p - s_tokOut[k]));
        }
        uint off = s_tokOff[k]; // >= 1 and <= ms (validated in pass 1)
        uint q = p - off;
        if (q >= ms) q = (ms - off) + ((p - ms) % off); // periodic self-overlapping match
        p = q;
        hi = k + 1u;
    }
    return 0u; // unreachable for validated token tables
}

// Value of output word w of the current chunk; `hint` is a token index <= the token of byte 4w.
uint resolveWord(ResolveCtx c, uint w, inout uint hint) {
    uint p0 = w * 4u;
    if (p0 >= c.chunkOut0 && p0 + 4u <= c.chunkOutEnd) {
        uint k = findToken(p0, hint, c.chunkTokens);
        hint = k;
        uint ms = s_tokMatch[k];
        if (p0 + 4u <= ms) {
            return cyfold::readU32Unaligned(gCompressed, c.litPtr + s_tokLit[k] + (p0 - s_tokOut[k]));
        }
        if (p0 >= ms && p0 + 4u <= s_tokOut[k + 1u]) {
            uint off = s_tokOff[k];
            if (off >= 4u && p0 - off + 4u <= c.memLimit) {
                return loadFinalWordUnaligned(c, p0 - off);
            }
            if (off == 1u && p0 - 1u < c.memLimit) {
                uint b = loadFinalByte(c, p0 - 1u);
                return b * 0x01010101u;
            }
        }
    }
    uint v = 0u;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        v |= resolveByte(c, p0 + i) << (i * 8u);
    }
    return v;
}

// ---------------------------------------------------------------------------------------------
// FastV2 block decoder: all 32 lanes, uniform control flow, returns the same status in every lane.
// ---------------------------------------------------------------------------------------------
uint decodeFastV2Parallel(uint payloadOff, uint payloadSize, uint dstBase, uint outSize, uint tid) {
    if (payloadSize < 32u) return 401u;
    uint tokenCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 0u);
    uint literalCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 4u);
    uint matchCount = cyfold::readU32Unaligned(gCompressed, payloadOff + 8u);
    uint ext8Count = cyfold::readU32Unaligned(gCompressed, payloadOff + 12u);
    uint ext16Count = cyfold::readU32Unaligned(gCompressed, payloadOff + 16u);
    uint offsetWidth = cyfold::readU32Unaligned(gCompressed, payloadOff + 20u);
    uint res0 = cyfold::readU32Unaligned(gCompressed, payloadOff + 24u);
    uint res1 = cyfold::readU32Unaligned(gCompressed, payloadOff + 28u);
    if (res0 != 0u || res1 != 0u || (offsetWidth != 2u && offsetWidth != 3u)) return 402u;
    // outSize <= 2^18: every bound below keeps all sums < 2^21.
    if (tokenCount == 0u || tokenCount > outSize || matchCount > tokenCount || ext8Count > 2u * tokenCount ||
        ext16Count > ext8Count || literalCount > outSize) return 403u;
    uint offsetBytes = cyfold::alignUp4(matchCount * offsetWidth);
    uint ext16Bytes = cyfold::alignUp4(ext16Count * 2u);
    uint total = 32u + offsetBytes + ext16Bytes + tokenCount + ext8Count + literalCount;
    if (total != payloadSize) return 404u;

    uint offsetsPtr = payloadOff + 32u;
    uint ext16Ptr = offsetsPtr + offsetBytes;
    uint tokensPtr = ext16Ptr + ext16Bytes;
    uint ext8Ptr = tokensPtr + tokenCount;
    uint litPtr = ext8Ptr + ext8Count;

    bool useWave = groupIsOneSubgroup(tid);

    uint tokBase = 0u;
    uint ext8Base = 0u;
    uint ext16Base = 0u;
    uint offBase = 0u;
    uint litBase = 0u;
    uint outBase = 0u;
    uint chunkIdx = 0u;
    uint err = 0u;

    if (tid == 0u) {
        s_carry[0] = 0u;
        s_carry[1] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    while (tokBase < tokenCount) {
        uint chunkTokens = min(kTokensPerChunk, tokenCount - tokBase);
        uint chunkOut0 = outBase;

        // ---------------- Pass 1: parallel token parse
        for (uint r = 0u; r < chunkTokens; r += 32u) {
            uint t = r + tid;
            bool active = t < chunkTokens;
            uint tok = active ? cyfold::readU8(gCompressed, tokensPtr + tokBase + t) : 0u;
            uint ln = tok >> 4u;
            uint mn = tok & 0x0Fu;
            uint litExt = (ln == 15u) ? 1u : 0u;
            uint matExt = (mn == 15u) ? 1u : 0u;
            uint hasMatch = (mn != 0u) ? 1u : 0u;

            uint tot0 = 0u;
            uint pre0 = exclusiveScan(litExt + matExt + (hasMatch << 8u), tid, useWave, tot0);
            uint e8 = ext8Base + (pre0 & 0xFFu); // ext8Base <= ext8Count <= 2^19
            uint offIdx = offBase + (pre0 >> 8u);

            bool bad = false;
            uint litE = 0u;
            uint matE = 0u;
            if (litExt + matExt > 0u) {
                if (e8 + litExt + matExt > ext8Count) {
                    bad = true;
                } else {
                    if (litExt != 0u) litE = cyfold::readU8(gCompressed, ext8Ptr + e8);
                    if (matExt != 0u) matE = cyfold::readU8(gCompressed, ext8Ptr + e8 + litExt);
                }
            }
            uint litWide = (litExt != 0u && litE == 255u) ? 1u : 0u;
            uint matWide = (matExt != 0u && matE == 255u) ? 1u : 0u;
            uint tot1 = 0u;
            uint e16 = ext16Base + exclusiveScan(litWide + matWide, tid, useWave, tot1);
            if (litWide + matWide > 0u && e16 + litWide + matWide > ext16Count) bad = true;

            uint litLen = ln;
            uint matchLen = (mn != 0u) ? mn + 3u : 0u;
            if (!bad) {
                if (litExt != 0u) {
                    litLen = (litWide != 0u) ? 270u + cyfold::readU16(gCompressed, ext16Ptr + e16 * 2u) : 15u + litE;
                }
                if (matExt != 0u) {
                    matchLen = (matWide != 0u) ? 273u + cyfold::readU16(gCompressed, ext16Ptr + (e16 + litWide) * 2u)
                                               : 18u + matE;
                }
            }
            uint offset = 0u;
            if (hasMatch != 0u && !bad) {
                if (offIdx >= matchCount) {
                    bad = true;
                } else {
                    offset = cyfold::readU32Unaligned(gCompressed, offsetsPtr + offIdx * offsetWidth);
                    offset = (offsetWidth == 3u) ? (offset & 0xFFFFFFu) : (offset & 0xFFFFu);
                }
            }
            if (!active || bad) {
                litLen = 0u;
                matchLen = 0u;
            }
            if (active && litLen + matchLen == 0u) bad = true;

            // litLen <= 65805, matchLen <= 65808: 32-lane totals < 2^22.
            uint totLit = 0u;
            uint litPre = exclusiveScan(litLen, tid, useWave, totLit);
            uint totMatch = 0u;
            uint matchPre = exclusiveScan(matchLen, tid, useWave, totMatch);
            uint outStart = outBase + litPre + matchPre;
            uint matchStart = outStart + litLen;
            uint litSrc = litBase + litPre;
            if (active && !bad) {
                if (litSrc + litLen > literalCount || matchStart + matchLen > outSize) bad = true;
                if (hasMatch != 0u && (offset == 0u || offset > matchStart)) bad = true;
                s_tokOut[t] = outStart;
                s_tokMatch[t] = matchStart;
                s_tokLit[t] = litSrc;
                s_tokOff[t] = offset;
            }

            ext8Base += tot0 & 0xFFu;
            offBase += tot0 >> 8u;
            ext16Base += tot1;
            litBase += totLit;
            outBase += totLit + totMatch;
            if (anyLane(bad, tid, useWave)) {
                err = 405u;
                break;
            }
            if (ext8Base > ext8Count || ext16Base > ext16Count || offBase > matchCount ||
                litBase > literalCount || outBase > outSize) {
                err = 406u;
                break;
            }
        }
        if (err != 0u) break;

        if (tid == 0u) s_tokOut[chunkTokens] = outBase;
        GroupMemoryBarrierWithGroupSync();

        // ---------------- Pass 2: word-parallel resolve of [chunkOut0, outBase)
        bool lastChunk = (tokBase + chunkTokens == tokenCount);
        uint wFirst = chunkOut0 >> 2u;
        uint wLast = (outBase - 1u) >> 2u; // outBase > chunkOut0: every token emits >= 1 byte
        bool tailIsCarry = !lastChunk && (outBase & 3u) != 0u;

        ResolveCtx c;
        c.dstBase = dstBase;
        c.litPtr = litPtr;
        c.chunkOut0 = chunkOut0;
        c.chunkOutEnd = outBase;
        c.chunkTokens = chunkTokens;
        c.oldCarry = s_carry[chunkIdx & 1u];

        uint hint = 0u;
        for (uint stepWord = wFirst; stepWord <= wLast; stepWord += kStepWords) {
            c.memLimit = stepWord * 4u;
            c.ringLowWord = (stepWord + kStepWords > kRingWords) ? (stepWord + kStepWords - kRingWords) : 0u;
            [unroll]
            for (uint j = 0u; j < kWordsPerLaneStep; ++j) {
                uint w = stepWord + j * 32u + tid;
                if (w <= wLast) {
                    uint v = resolveWord(c, w, hint);
                    if (w == wLast && tailIsCarry) {
                        s_carry[(chunkIdx + 1u) & 1u] = v;
                    } else {
                        s_ring[w & kRingMask] = v;
                        gOutput.Store(dstBase + w * 4u, v);
                    }
                }
            }
            // Storage + groupshared barrier: this step's words are final for the next step / chunk.
            AllMemoryBarrierWithGroupSync();
        }

        tokBase += chunkTokens;
        chunkIdx += 1u;
    }

    if (err != 0u) return err;
    if (outBase != outSize || litBase != literalCount || offBase != matchCount || ext8Base != ext8Count ||
        ext16Base != ext16Count) {
        return 407u;
    }
    return 0u;
}

// Overflow-safe block range checks for v2 blocks (<= 256 KiB). Returns 0 on success.
uint validateBlockRangesV2(cyfold::gpu::DispatchDesc dd, cyfold::gpu::BlockDesc d) {
    if (d.compressedOffsetHi != 0u || d.uncompressedOffsetHi != 0u) return 12u;
    if (d.compressedSize > dd.frameByteSize || d.compressedOffsetLo > dd.frameByteSize - d.compressedSize) return 1u;
    if (d.uncompressedSize == 0u || d.uncompressedSize > kMaxBlockBytesV2) return 13u;
    if (d.uncompressedSize > dd.outputByteSize ||
        d.uncompressedOffsetLo > dd.outputByteSize - d.uncompressedSize) return 1u;
    if ((d.uncompressedOffsetLo & 3u) != 0u) return 14u;
    return 0u;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csDecodeFastV2(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint tid = localId.x;
    uint errCount = 0u;
    uint errStride = 0u;
    gErrorFlags.GetDimensions(errCount, errStride);

    uint blockIdx = 0u;
    if (!cyfold::resolveBlockIndex(gDispatch, groupId.x, errCount, blockIdx)) return;

    uint err = cyfold::checkDirectoryEntry(
        gDispatch, cyfold::bufferBytes(gCompressed), cyfold::bufferBytesRW(gOutput), blockIdx);
    if (err == 0u) err = cyfold::checkFrameVersion(gCompressed, gDispatch.frameByteSize, 2u);
    if (err != 0u) {
        if (tid == 0u) gErrorFlags[blockIdx] = err;
        return;
    }

    cyfold::gpu::BlockDesc desc =
        cyfold::loadBlockDesc(gCompressed, gDispatch.directoryOffset, blockIdx);
    uint mode = cyfold::readBlockMode(desc);
    if (!cyfold::shaderOwnsMode(cyfold::kShaderIdFastV2, mode)) return; // routed to another shader

    err = validateBlockRangesV2(gDispatch, desc);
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

    err = decodeFastV2Parallel(desc.compressedOffsetLo, desc.compressedSize,
                               desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    if (tid == 0u) gErrorFlags[blockIdx] = err;
}
