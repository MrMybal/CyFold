// CyFold GPU Compute Decoder — format v2 Fast profile (FastV2, docs/FormatV2.md).
// 1 workgroup (128 threads = 4 x 32-lane warps) per independent <= 256 KiB block; owns StoredRaw +
// Fast blocks of v2 frames.
//
// Unlike the v1 decoder (one lane reconstructs the whole block), every thread works on every block.
// The block is processed in chunks of up to kTokensPerChunk tokens:
//   Preload         : the chunk's token bytes, ext8 bytes and offsets are copied to groupshared with
//                     one round of independent loads (the parse below then never waits on memory,
//                     except for the rare ext16 words).
//   Pass 1 (parse)  : 32 tokens per round, one per lane. FastV2 extensions are one ext8 byte (+ one
//                     ext16 word on 255) per 15 nibble, so every per-token stream cursor (ext8, ext16,
//                     offset, literal, output position) is an exclusive prefix sum of lane-local
//                     values. Each warp computes the same parse redundantly (lane = tid & 31), which
//                     keeps every running total uniform across the workgroup without cross-warp
//                     reductions; warp 0 writes the token records.
//   Pass 2 (resolve): the chunk's output is produced in steps of kStepWords words, threads owning
//                     consecutive 32-bit words (no byte write races, balanced work even for one long
//                     match). Each byte takes one hop: it is a literal (literal stream), a copy of an
//                     already final byte (earlier step, read back from gOutput), or a copy of a byte
//                     of the current step, recorded as a pointer. Pointers always go strictly backwards,
//                     so pointer jumping (each round replaces a pointer by its target's entry) resolves
//                     every chain in <= log2(kStepBytes) rounds, whatever the dependency structure.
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

static const uint kThreads = 128u;          // numthreads (Vulkan guarantees >= 128 invocations)
static const uint kMaxBlockBytesV2 = 262144u;
static const uint kTokensPerChunk = 512u;   // token records kept in groupshared per chunk
static const uint kWordsPerLaneStep = 2u;   // output words per thread between two barriers
static const uint kStepWords = kThreads * kWordsPerLaneStep;
static const uint kStepBytes = kStepWords * 4u;
static const uint kStepLog2 = 10u;          // kStepBytes == 1 << kStepLog2
static const uint kPending = 0x80000000u;   // s_pv entry flag: low bits = index of the source byte

groupshared uint s_tokOut[kTokensPerChunk + 1u]; // output position of the token's first byte (+ sentinel)
groupshared uint s_tokMatch[kTokensPerChunk];    // output position of the token's first match byte
groupshared uint s_tokLit[kTokensPerChunk];      // literal-stream index of the token's first literal
groupshared uint s_tokOff[kTokensPerChunk];      // match offset (0 = no match)
groupshared uint s_preTok[kTokensPerChunk / 4u + 2u];        // chunk token bytes
groupshared uint s_preExt8[2u * kTokensPerChunk / 4u + 2u];  // chunk ext8 bytes (<= 2 per token)
groupshared uint s_preOff[3u * kTokensPerChunk / 4u + 2u];   // chunk offsets (<= 3 bytes per token)
groupshared uint s_scan[32];
groupshared uint s_flag;
groupshared uint s_carry[2];                     // resolved bytes of a word split between two chunks
// Pointer-jumping entries, 16 bits per step byte (value, or 0x8000 | source index), double-buffered:
// buffer b holds byte i at s_pv[b * kStepBytes / 2 + i / 2], half i & 1. A thread owns the two uints
// of each of its words, so there are no sub-word write races.
groupshared uint s_pv[kStepBytes];
groupshared uint s_pendStamp[2];                 // "some entry is still pending" (unique stamp per round)

// ---------------------------------------------------------------------------------------------
// Warp-level collectives. Every warp feeds identical values (redundant parse), so the result is the
// same in all threads of the workgroup. useWave: subgroups are exactly the 32-thread warps
// (lane index == tid & 31); otherwise groupshared fallback. Must be called in uniform control flow.
// ---------------------------------------------------------------------------------------------
uint exclusiveScan(uint v, uint tid, bool useWave, out uint total) {
    uint lane = tid & 31u;
    if (useWave) {
        uint inc = v;
        for (uint d = 1u; d < 32u; d <<= 1u) {
            uint o = WaveReadLaneAt(inc, lane >= d ? lane - d : lane);
            if (lane >= d) inc += o;
        }
        total = WaveReadLaneAt(inc, 31u);
        return inc - v;
    }
    if (tid < 32u) s_scan[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1u; d < 32u; d <<= 1u) {
        uint o = (tid < 32u && lane >= d) ? s_scan[lane - d] : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) s_scan[tid] += o;
        GroupMemoryBarrierWithGroupSync();
    }
    uint incl = s_scan[lane];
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

// Execution + memory barrier at workgroup scope covering storage-buffer and groupshared memory
// (GLSL barrier() + groupMemoryBarrier()). AllMemoryBarrierWithGroupSync uses Device memory scope,
// which is not needed for visibility between invocations of one workgroup.
void workgroupStorageBarrier() {
    spirv_asm {
        OpControlBarrier $(2u) $(2u) $(0x148u);
    };
}

// Uniform: true when every subgroup is one aligned 32-thread warp.
bool warpsAreSubgroups(uint tid) {
    bool mine = WaveActiveCountBits(true) == 32u && WaveActiveAllTrue(WaveGetLaneIndex() == (tid & 31u));
    if (tid == 0u) s_flag = 1u;
    GroupMemoryBarrierWithGroupSync();
    if (!mine) s_flag = 0u;
    GroupMemoryBarrierWithGroupSync();
    bool r = s_flag != 0u;
    GroupMemoryBarrierWithGroupSync();
    return r;
}

uint preByte(uint w, uint absPos) {
    return (w >> ((absPos & 3u) * 8u)) & 0xFFu;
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
    uint memLimit;      // output bytes < memLimit are final in gOutput
    uint oldCarry;      // bytes [chunkOut0 & ~3, chunkOut0) resolved by the previous chunk
};

// Final output word wi (wi < memLimit / 4).
uint loadFinalWord(ResolveCtx c, uint wi) {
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
    // Short forward probe first: consecutive words of a thread usually stay in the same token.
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

uint carryByte(ResolveCtx c, uint p) {
    return (c.oldCarry >> ((p & 3u) * 8u)) & 0xFFu;
}

// Single hop for match byte p of token k (p in its match part): final value, or kPending | step
// index of the source byte. Further hops are left to the pointer-jumping rounds: chasing them here
// diverges badly (measured slower).
uint matchHop(ResolveCtx c, uint p, uint k) {
    uint ms = s_tokMatch[k];
    uint off = s_tokOff[k]; // 1 <= off <= ms (validated in pass 1)
    uint q = p - off;
    if (q >= ms) q = (ms - off) + ((p - ms) % off); // periodic self-overlapping match
    if (q < c.memLimit) return loadFinalByte(c, q);
    if (q < c.chunkOut0) return carryByte(c, q);
    return kPending | (q - c.memLimit); // memLimit <= q < p < memLimit + kStepBytes
}

// Single hop for byte p of the current step (p >= memLimit, chunkOut0 <= p < chunkOutEnd);
// k is a token index <= the token of p and is advanced to it.
uint firstHop(ResolveCtx c, uint p, inout uint k) {
    while (k + 1u < c.chunkTokens && s_tokOut[k + 1u] <= p) k += 1u;
    uint ms = s_tokMatch[k];
    if (p < ms) {
        return cyfold::readU8(gCompressed, c.litPtr + s_tokLit[k] + (p - s_tokOut[k]));
    }
    return matchHop(c, p, k);
}

uint4 wordBytes(uint v) {
    return uint4(v & 0xFFu, (v >> 8u) & 0xFFu, (v >> 16u) & 0xFFu, v >> 24u);
}

bool anyPending(uint4 e) {
    return ((e.x | e.y | e.z | e.w) & kPending) != 0u;
}

// First-hop entries of output word w of the current step; `hint` is a token index <= the token of
// byte 4w. Whole-word fast paths: literal run, or match whose source word is already final.
uint4 resolveWordHop(ResolveCtx c, uint w, inout uint hint) {
    uint p0 = w * 4u;
    if (p0 >= c.chunkOut0 && p0 + 4u <= c.chunkOutEnd) {
        uint k = findToken(p0, hint, c.chunkTokens);
        hint = k;
        uint ms = s_tokMatch[k];
        if (p0 + 4u <= ms) {
            return wordBytes(cyfold::readU32Unaligned(gCompressed, c.litPtr + s_tokLit[k] + (p0 - s_tokOut[k])));
        }
        if (p0 >= ms && p0 + 4u <= s_tokOut[k + 1u]) {
            uint off = s_tokOff[k];
            if (off >= 4u && p0 - off + 4u <= c.memLimit) {
                return wordBytes(loadFinalWordUnaligned(c, p0 - off));
            }
            return uint4(matchHop(c, p0, k), matchHop(c, p0 + 1u, k),
                         matchHop(c, p0 + 2u, k), matchHop(c, p0 + 3u, k));
        }
    }
    // Word straddling token / chunk boundaries: byte by byte, tokens found incrementally.
    uint4 r = uint4(0u, 0u, 0u, 0u);
    bool found = false;
    uint k = hint;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint p = p0 + i;
        uint v = 0u; // bytes >= chunkOutEnd read 0
        if (p < c.chunkOut0) {
            v = carryByte(c, p);
        } else if (p < c.chunkOutEnd) {
            if (!found) {
                k = findToken(p, hint, c.chunkTokens);
                found = true;
            }
            v = firstHop(c, p, k);
        }
        r[i] = v;
    }
    if (found) hint = k;
    return r;
}

uint encodeEntry(uint e) {
    return ((e & kPending) != 0u) ? (0x8000u | (e & (kStepBytes - 1u))) : (e & 0xFFu);
}

uint loadEntry(uint buf, uint i) {
    uint h = (s_pv[buf * (kStepBytes / 2u) + (i >> 1u)] >> ((i & 1u) * 16u)) & 0xFFFFu;
    return ((h & 0x8000u) != 0u) ? (kPending | (h & (kStepBytes - 1u))) : h;
}

uint4 jumpEntries(uint buf, uint4 e) {
    uint4 r = e;
    if ((e.x & kPending) != 0u) r.x = loadEntry(buf, e.x & (kStepBytes - 1u));
    if ((e.y & kPending) != 0u) r.y = loadEntry(buf, e.y & (kStepBytes - 1u));
    if ((e.z & kPending) != 0u) r.z = loadEntry(buf, e.z & (kStepBytes - 1u));
    if ((e.w & kPending) != 0u) r.w = loadEntry(buf, e.w & (kStepBytes - 1u));
    return r;
}

// Entries of step word `wordIdx` into buffer `buf`.
void storeEntries(uint buf, uint wordIdx, uint4 e) {
    uint base = buf * (kStepBytes / 2u) + wordIdx * 2u;
    s_pv[base] = encodeEntry(e.x) | (encodeEntry(e.y) << 16u);
    s_pv[base + 1u] = encodeEntry(e.z) | (encodeEntry(e.w) << 16u);
}

// Packs four resolved entries (pending bits cannot remain after the jumping rounds; masked anyway).
uint packEntries(uint4 e) {
    return (e.x & 0xFFu) | ((e.y & 0xFFu) << 8u) | ((e.z & 0xFFu) << 16u) | ((e.w & 0xFFu) << 24u);
}

// ---------------------------------------------------------------------------------------------
// FastV2 block decoder: all threads, uniform control flow, returns the same status in every thread.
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

    bool useWave = warpsAreSubgroups(tid);
    uint lane = tid & 31u;

    uint tokBase = 0u;
    uint ext8Base = 0u;
    uint ext16Base = 0u;
    uint offBase = 0u;
    uint litBase = 0u;
    uint outBase = 0u;
    uint chunkIdx = 0u;
    uint err = 0u;

    uint stepCounter = 0u; // uniform; makes every s_pendStamp value unique within the block
    if (tid == 0u) {
        s_carry[0] = 0u;
        s_carry[1] = 0u;
        s_pendStamp[0] = 0xFFFFFFFFu;
        s_pendStamp[1] = 0xFFFFFFFFu;
    }
    GroupMemoryBarrierWithGroupSync();

    while (tokBase < tokenCount) {
        uint chunkTokens = min(kTokensPerChunk, tokenCount - tokBase);
        uint chunkOut0 = outBase;

        // ---------------- Preload (one round of independent loads). Every loaded word holds at least
        // one byte of its stream, which lies inside the validated payload.
        uint tokStart = tokensPtr + tokBase;
        uint tokA = tokStart & ~3u;
        uint tokWords = (tokStart + chunkTokens - tokA + 3u) >> 2u;              // <= 129
        uint ext8Avail = min(2u * chunkTokens, ext8Count - ext8Base);
        uint ext8Start = ext8Ptr + ext8Base;
        uint ext8A = ext8Start & ~3u;
        uint ext8Words = ext8Avail == 0u ? 0u : (ext8Start + ext8Avail - ext8A + 3u) >> 2u; // <= 257
        uint offAvail = min(chunkTokens, matchCount - offBase);
        uint offStart = offsetsPtr + offBase * offsetWidth;
        uint offA = offStart & ~3u;
        uint offWords = offAvail == 0u ? 0u : (offStart + offAvail * offsetWidth - offA + 3u) >> 2u; // <= 385
        for (uint i = tid; i < tokWords; i += kThreads) s_preTok[i] = gCompressed.Load(tokA + i * 4u);
        for (uint i = tid; i < ext8Words; i += kThreads) s_preExt8[i] = gCompressed.Load(ext8A + i * 4u);
        for (uint i = tid; i < offWords; i += kThreads) s_preOff[i] = gCompressed.Load(offA + i * 4u);
        uint ext8Chunk0 = ext8Base;
        uint offChunk0 = offBase;
        GroupMemoryBarrierWithGroupSync();

        // ---------------- Pass 1: parallel token parse (redundant in every warp)
        for (uint r = 0u; r < chunkTokens; r += 32u) {
            uint t = r + lane;
            bool active = t < chunkTokens;
            uint tok = 0u;
            if (active) {
                uint x = tokStart + t;
                tok = preByte(s_preTok[(x - tokA) >> 2u], x);
            }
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
                // e8 - ext8Chunk0 < 2 * chunkTokens, so in range of the preload when <= ext8Count.
                if (e8 + litExt + matExt > ext8Count) {
                    bad = true;
                } else {
                    uint x = ext8Start + (e8 - ext8Chunk0);
                    if (litExt != 0u) litE = preByte(s_preExt8[(x - ext8A) >> 2u], x);
                    x += litExt;
                    if (matExt != 0u) matE = preByte(s_preExt8[(x - ext8A) >> 2u], x);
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
                    // offIdx - offChunk0 < chunkTokens and < matchCount - offChunk0: inside the preload.
                    uint x = offStart + (offIdx - offChunk0) * offsetWidth;
                    uint wi = (x - offA) >> 2u;
                    uint sh = (x & 3u) * 8u;
                    uint w0 = s_preOff[wi];
                    uint w1 = s_preOff[wi + 1u]; // slack word; only used for bytes inside the preload
                    offset = (sh == 0u) ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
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
                if (tid < 32u) {
                    s_tokOut[t] = outStart;
                    s_tokMatch[t] = matchStart;
                    s_tokLit[t] = litSrc;
                    s_tokOff[t] = offset;
                }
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
            uint stamp = stepCounter << 4u; // <= 2^14 steps per block: no wrap, never 0xFFFFFFFF
            stepCounter += 1u;

            // First hop of every owned byte (registers + s_pv).
            uint4 e[kWordsPerLaneStep];
            bool pending = false;
            [unroll]
            for (uint j = 0u; j < kWordsPerLaneStep; ++j) {
                uint w = stepWord + j * kThreads + tid;
                e[j] = uint4(0u, 0u, 0u, 0u);
                if (w <= wLast) {
                    e[j] = resolveWordHop(c, w, hint);
                    pending = pending || anyPending(e[j]);
                    storeEntries(0u, j * kThreads + tid, e[j]);
                }
            }
            if (pending) s_pendStamp[0] = stamp;
            GroupMemoryBarrierWithGroupSync();

            if (s_pendStamp[0] == stamp) {
                // Pointer jumping: chains inside the step are < kStepBytes long, so kStepLog2 + 1
                // rounds always suffice. Round r reads buffer (r - 1) & 1 and writes buffer r & 1; the
                // stamp slots alternate the same way, so one barrier per round is enough.
                for (uint r = 1u; r <= kStepLog2 + 1u; ++r) {
                    bool still = false;
                    [unroll]
                    for (uint j = 0u; j < kWordsPerLaneStep; ++j) {
                        if (stepWord + j * kThreads + tid <= wLast) {
                            e[j] = jumpEntries((r - 1u) & 1u, e[j]);
                            still = still || anyPending(e[j]);
                            storeEntries(r & 1u, j * kThreads + tid, e[j]);
                        }
                    }
                    if (still) s_pendStamp[r & 1u] = stamp + r;
                    GroupMemoryBarrierWithGroupSync();
                    if (s_pendStamp[r & 1u] != stamp + r) break;
                }
            }

            [unroll]
            for (uint j = 0u; j < kWordsPerLaneStep; ++j) {
                uint w = stepWord + j * kThreads + tid;
                if (w <= wLast) {
                    uint v = packEntries(e[j]);
                    if (w == wLast && tailIsCarry) {
                        s_carry[(chunkIdx + 1u) & 1u] = v;
                    } else {
                        gOutput.Store(dstBase + w * 4u, v);
                    }
                }
            }
            // This step's words are final for the next step / chunk (also protects s_pv reuse).
            workgroupStorageBarrier();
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
[numthreads(128, 1, 1)]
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
        uint fullWords = desc.uncompressedSize >> 2u;
        for (uint w = tid; w < fullWords; w += kThreads) {
            gOutput.Store(desc.uncompressedOffsetLo + w * 4u,
                          cyfold::readU32Unaligned(gCompressed, desc.compressedOffsetLo + w * 4u));
        }
        uint tail = desc.uncompressedSize & 3u;
        if (tail > 0u && tid == 0u) {
            uint word = 0u;
            for (uint k = 0u; k < tail; ++k) {
                word |= cyfold::readU8(gCompressed, desc.compressedOffsetLo + fullWords * 4u + k) << (k * 8u);
            }
            gOutput.Store(desc.uncompressedOffsetLo + fullWords * 4u, word);
        }
        if (tid == 0u) gErrorFlags[blockIdx] = 0u;
        return;
    }

    err = decodeFastV2Parallel(desc.compressedOffsetLo, desc.compressedSize,
                               desc.uncompressedOffsetLo, desc.uncompressedSize, tid);
    if (tid == 0u) gErrorFlags[blockIdx] = err;
}
