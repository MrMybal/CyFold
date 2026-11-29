// CyFold parallel-layout LZ engine (docs/ParallelLayout.md), textually included by the parallel decode
// shaders after they declare gCompressed / gOutput / gScratch (and `import CyFoldShared;`).
//
// One workgroup of kThreads (128 or 256 = 4 or 8 x 32-lane warps) decodes one block. LZ blocks are processed in
// chunks of up to kTokensPerChunk tokens (Fast tokens or Balanced sequences):
//   Preload         : the chunk's per-token bytes are copied to groupshared with one round of
//                     independent loads.
//   Pass 1 (parse)  : 32 tokens per round, one per lane. Every per-token stream cursor is an exclusive
//                     prefix sum of lane-local values (and, for Balanced, the repeat-offset state is
//                     an exclusive scan of composed state functions). Each warp computes the same parse
//                     redundantly (lane = tid & 31), so running totals are uniform across the workgroup
//                     without cross-warp reductions; warp 0 writes the token records.
//   Pass 2 (resolve): the chunk's output is produced in steps of kStepWords words, threads owning
//                     consecutive 32-bit words (no byte write races, balanced work even for one long
//                     match). Each byte takes one hop: a literal, a copy of an already final byte
//                     (earlier step, read back from the destination), or a pointer to a byte of the
//                     current step. Pointers always go strictly backwards, so pointer jumping resolves
//                     every chain in <= log2(kStepBytes) + 1 rounds, whatever the dependency structure.
//
// Subgroups: the collectives use subgroup shuffles when every subgroup is exactly one aligned 32-lane
// warp, and a groupshared fallback otherwise (any subgroup size, e.g. 8-lane CPU rasterizers, wave64).
//
// Security: every count / offset comes from untrusted data and is validated with overflow-free 32-bit
// arithmetic before use; all loops are bounded; every barrier is reached in workgroup-uniform control
// flow; reads stay inside the validated payload / scratch slot, writes inside the destination block.

// Workgroup size: 128 (Vulkan minimum, default) or 256 (-DCYFOLD_PARALLEL_THREADS=256, picked by the
// host when maxComputeWorkGroupInvocations allows it: twice the output words per resolve step).
#if !defined(CYFOLD_PARALLEL_THREADS)
#define CYFOLD_PARALLEL_THREADS 128
#endif
static const uint kThreads = CYFOLD_PARALLEL_THREADS;
static const uint kWarps = kThreads / 32u;
static const uint kParallelMaxBlockBytes = 262144u;
static const uint kTokensPerChunk = 512u;   // token records kept in groupshared per chunk
static const uint kWordsPerLaneStep = 2u;   // output words per thread between two barriers
static const uint kStepWords = kThreads * kWordsPerLaneStep;
static const uint kStepBytes = kStepWords * 4u;
static const uint kStepLog2 = (kThreads == 256u) ? 11u : 10u; // kStepBytes == 1 << kStepLog2
static const uint kPending = 0x80000000u;   // resolve entry flag: low bits = index of the source byte
static const uint kScratchSlots = 5u;       // rANS literals / litLen / matchLen / offset codes / stage

// One groupshared pool aliased by the successive phases of a block (rANS tables, then LZ token records
// and resolve entries, then Structured filter scratch), so that all four rANS tables fit next to each
// other inside the 32 KiB Vulkan minimum.
//   LZ phase      : token records (4 x 512 + 1), chunk preload (130 + 258 + 386), resolve entries.
static const uint kPoolTokOut = 0u;                      // 513: output position of a token's first byte
static const uint kPoolTokMatch = 513u;                  // 512: output position of its first match byte
static const uint kPoolTokLit = 1025u;                   // 512: literal-stream index of its first literal
static const uint kPoolTokOff = 1537u;                   // 512: match offset (0 = no match)
static const uint kPoolPreA = 2049u;                     // 130: Fast tokens / Balanced litLen codes
static const uint kPoolPreB = 2179u;                     // 258: Fast ext8 / Balanced matchLen codes
static const uint kPoolPreC = 2437u;                     // 386: Fast offsets / Balanced offset codes
static const uint kPoolPv = 2823u;                       // kStepBytes: pointer-jumping entries (2 x 16-bit)
static const uint kPoolLzWords = kPoolPv + kStepBytes;
//   rANS phase    : per stream: slot -> symbol (1024), symbol -> freq | cdf (256), entry -> cdf | sym
//                   (256), lane word offsets / ends (2 x 32), lane bytes (32).
static const uint kRansSlot = 0u;
static const uint kRansFc = 1024u;
static const uint kRansEcdf = 1280u;
static const uint kRansLaneOff = 1536u;
static const uint kRansLaneEnd = 1568u;
static const uint kRansLaneBytes = 1600u;
static const uint kRansStreamWords = 1632u;
static const uint kPoolRansWords = 4u * kRansStreamWords;
#if defined(CYFOLD_PARALLEL_NEEDS_RANS)
static const uint kPoolWords = kPoolRansWords > kPoolLzWords ? kPoolRansWords : kPoolLzWords;
#else
static const uint kPoolWords = kPoolLzWords;
#endif
groupshared uint s_pool[kPoolWords];

groupshared uint s_scan[32];
groupshared uint s_rep[96];                      // repeat-offset scan fallback (3 x 32)
groupshared uint s_flag;
groupshared uint s_carry[2];                     // resolved bytes of a word split between two chunks
groupshared uint s_pendStamp[2];                 // "some entry is still pending" (unique stamp per round)
groupshared uint s_rErr;
groupshared uint s_rTableErr[4];

// ---------------------------------------------------------------------------------------------
// Collectives. Every warp feeds identical values (redundant parse), so the result is the same in all
// threads of the workgroup. Must be called in uniform control flow.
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

// Uniform: true when every subgroup is one aligned 32-thread warp (subgroup ops are then used inside
// each warp); false on any other subgroup size / layout.
bool warpsAreSubgroups(uint tid) {
    bool mine = WaveGetLaneCount() == 32u && WaveActiveCountBits(true) == 32u &&
                WaveActiveAllTrue(WaveGetLaneIndex() == (tid & 31u));
    if (tid == 0u) s_flag = 1u;
    GroupMemoryBarrierWithGroupSync();
    // Several threads may clear the flag: atomic, since concurrent plain stores (even of one value)
    // are a data race under the Vulkan memory model.
    if (!mine) InterlockedAnd(s_flag, 0u);
    GroupMemoryBarrierWithGroupSync();
    bool r = s_flag != 0u;
    GroupMemoryBarrierWithGroupSync();
    return r;
}

// Broadcasts thread 0's value to the workgroup (storage + groupshared barrier first).
uint shareThread0(uint tid, uint value) {
    if (tid == 0u) s_flag = value;
    workgroupStorageBarrier();
    uint r = s_flag;
    GroupMemoryBarrierWithGroupSync();
    return r;
}

uint preByte(uint w, uint absPos) {
    return (w >> ((absPos & 3u) * 8u)) & 0xFFu;
}

// Little-endian 24-bit read touching only the words that hold bytes [p, p + 3).
uint readU24(ByteAddressBuffer buf, uint p) {
    uint a = p & ~3u;
    uint sh = (p & 3u) * 8u;
    uint w0 = buf.Load(a);
    if (sh <= 8u) return (w0 >> sh) & 0xFFFFFFu;
    uint w1 = buf.Load(a + 4u);
    return ((w0 >> sh) | (w1 << (32u - sh))) & 0xFFFFFFu;
}

// ---------------------------------------------------------------------------------------------
// Scratch / block helpers
// ---------------------------------------------------------------------------------------------

// Overflow-safe block range checks for parallel-layout blocks (<= 256 KiB). Returns 0 on success.
uint validateParallelBlockRanges(cyfold::gpu::DispatchDesc dd, cyfold::gpu::BlockDesc d) {
    if (d.compressedOffsetHi != 0u || d.uncompressedOffsetHi != 0u) return 12u;
    if (d.compressedSize > dd.frameByteSize || d.compressedOffsetLo > dd.frameByteSize - d.compressedSize) return 1u;
    if (d.uncompressedSize == 0u || d.uncompressedSize > kParallelMaxBlockBytes) return 13u;
    if (d.uncompressedSize > dd.outputByteSize ||
        d.uncompressedOffsetLo > dd.outputByteSize - d.uncompressedSize) return 1u;
    if ((d.uncompressedOffsetLo & 3u) != 0u) return 14u;
    return 0u;
}

// Per-workgroup scratch of kScratchSlots slots of slotBytes (= stride / 5, a multiple of 4). Every
// access below is bounded by slotBytes, whatever stride the host passed. Returns 0 on success.
uint resolveParallelScratch(uint groupX, uint strideBytes, uint scratchBytes, out uint scratchBase,
                            out uint slotBytes) {
    scratchBase = 0u;
    slotBytes = 0u;
    if (strideBytes == 0u || (strideBytes % (kScratchSlots * 4u)) != 0u) return 15u;
    if (groupX >= scratchBytes / strideBytes) return 15u;
    scratchBase = groupX * strideBytes; // (groupX + 1) * stride <= scratchBytes < 2^32
    slotBytes = strideBytes / kScratchSlots;
    return 0u;
}

void copyRawCompressedToDst(bool dstScratch, uint srcBase, uint dstBase, uint byteCount, uint tid) {
    uint fullWords = byteCount >> 2u;
    for (uint w = tid; w < fullWords; w += kThreads) {
        uint v = cyfold::readU32Unaligned(gCompressed, srcBase + w * 4u);
        if (dstScratch) gScratch.Store(dstBase + w * 4u, v); else gOutput.Store(dstBase + w * 4u, v);
    }
    uint tail = byteCount & 3u;
    if (tail > 0u && tid == 0u) {
        uint word = 0u;
        for (uint k = 0u; k < tail; ++k) {
            word |= cyfold::readU8(gCompressed, srcBase + fullWords * 4u + k) << (k * 8u);
        }
        if (dstScratch) gScratch.Store(dstBase + fullWords * 4u, word); else gOutput.Store(dstBase + fullWords * 4u, word);
    }
}

// ---------------------------------------------------------------------------------------------
// Resolve pass
// ---------------------------------------------------------------------------------------------
struct LzStreams {
    bool dstScratch;    // destination is gScratch (Structured / Texture stage) instead of gOutput
    uint dstBase;       // byte offset of the block in the destination (4-byte aligned)
    bool litScratch;    // literals live in gScratch (decoded rANS) instead of gCompressed
    uint litPtr;        // byte offset of the literal stream
};

struct ResolveCtx {
    LzStreams s;
    uint chunkOut0;     // first output byte produced by this chunk
    uint chunkOutEnd;   // one past the last output byte produced by this chunk
    uint chunkTokens;   // token records in groupshared
    uint memLimit;      // output bytes < memLimit are final in the destination
    uint oldCarry;      // bytes [chunkOut0 & ~3, chunkOut0) resolved by the previous chunk
};

uint loadDstWord(LzStreams s, uint wi) {
    return s.dstScratch ? gScratch.Load(s.dstBase + wi * 4u) : gOutput.Load(s.dstBase + wi * 4u);
}

void storeDstWord(LzStreams s, uint wi, uint v) {
    if (s.dstScratch) gScratch.Store(s.dstBase + wi * 4u, v); else gOutput.Store(s.dstBase + wi * 4u, v);
}

uint readLitByte(LzStreams s, uint idx) {
    return s.litScratch ? cyfold::readU8RW(gScratch, s.litPtr + idx) : cyfold::readU8(gCompressed, s.litPtr + idx);
}

uint readLitWord(LzStreams s, uint idx) {
    return s.litScratch ? cyfold::readU32RW(gScratch, s.litPtr + idx)
                        : cyfold::readU32Unaligned(gCompressed, s.litPtr + idx);
}

uint loadFinalByte(ResolveCtx c, uint p) {
    return (loadDstWord(c.s, p >> 2u) >> ((p & 3u) * 8u)) & 0xFFu;
}

// Unaligned final 4 bytes [q, q + 4), q + 4 <= memLimit.
uint loadFinalWordUnaligned(ResolveCtx c, uint q) {
    uint wi = q >> 2u;
    uint rem = q & 3u;
    uint w0 = loadDstWord(c.s, wi);
    if (rem == 0u) return w0;
    uint w1 = loadDstWord(c.s, wi + 1u);
    uint sh = rem * 8u;
    return (w0 >> sh) | (w1 << (32u - sh));
}

// Largest k in [lo, hi) with s_pool[kPoolTokOut + (k)] <= p (requires s_pool[kPoolTokOut + (lo)] <= p).
uint findToken(uint p, uint lo, uint hi) {
    [unroll]
    for (uint i = 0u; i < 2u; ++i) {
        if (lo + 1u >= hi || s_pool[kPoolTokOut + (lo + 1u)] > p) return lo;
        lo += 1u;
    }
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1u;
        if (s_pool[kPoolTokOut + (mid)] <= p) lo = mid; else hi = mid;
    }
    return lo;
}

uint carryByte(ResolveCtx c, uint p) {
    return (c.oldCarry >> ((p & 3u) * 8u)) & 0xFFu;
}

// Single hop for match byte p of token k (p in its match part): final value, or kPending | step
// index of the source byte. Further hops are left to the pointer-jumping rounds (chasing them here
// diverges badly: measured slower).
uint matchHop(ResolveCtx c, uint p, uint k) {
    uint ms = s_pool[kPoolTokMatch + (k)];
    uint off = s_pool[kPoolTokOff + (k)]; // 1 <= off <= ms (validated in pass 1)
    uint q = p - off;
    if (q >= ms) q = (ms - off) + ((p - ms) % off); // periodic self-overlapping match
    if (q < c.memLimit) return loadFinalByte(c, q);
    if (q < c.chunkOut0) return carryByte(c, q);
    return kPending | (q - c.memLimit); // memLimit <= q < p < memLimit + kStepBytes
}

// Single hop for byte p of the current step (chunkOut0 <= p < chunkOutEnd); k is a token index <=
// the token of p and is advanced to it.
uint firstHop(ResolveCtx c, uint p, inout uint k) {
    while (k + 1u < c.chunkTokens && s_pool[kPoolTokOut + (k + 1u)] <= p) k += 1u;
    uint ms = s_pool[kPoolTokMatch + (k)];
    if (p < ms) return readLitByte(c.s, s_pool[kPoolTokLit + (k)] + (p - s_pool[kPoolTokOut + (k)]));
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
        uint ms = s_pool[kPoolTokMatch + (k)];
        if (p0 + 4u <= ms) {
            return wordBytes(readLitWord(c.s, s_pool[kPoolTokLit + (k)] + (p0 - s_pool[kPoolTokOut + (k)])));
        }
        if (p0 >= ms && p0 + 4u <= s_pool[kPoolTokOut + (k + 1u)]) {
            uint off = s_pool[kPoolTokOff + (k)];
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
    uint h = (s_pool[kPoolPv + (buf * (kStepBytes / 2u) + (i >> 1u))] >> ((i & 1u) * 16u)) & 0xFFFFu;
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
    s_pool[kPoolPv + (base)] = encodeEntry(e.x) | (encodeEntry(e.y) << 16u);
    s_pool[kPoolPv + (base + 1u)] = encodeEntry(e.z) | (encodeEntry(e.w) << 16u);
}

// Packs four resolved entries (pending bits cannot remain after the jumping rounds; masked anyway).
uint packEntries(uint4 e) {
    return (e.x & 0xFFu) | ((e.y & 0xFFu) << 8u) | ((e.z & 0xFFu) << 16u) | ((e.w & 0xFFu) << 24u);
}

// Per-block resolve state (uniform).
struct ResolveState {
    uint chunkIdx;
    uint stepCounter; // makes every s_pendStamp value unique within the block
};

ResolveState beginResolve(uint tid) {
    ResolveState st;
    st.chunkIdx = 0u;
    st.stepCounter = 0u;
    if (tid == 0u) {
        s_carry[0] = 0u;
        s_carry[1] = 0u;
        s_pendStamp[0] = 0xFFFFFFFFu;
        s_pendStamp[1] = 0xFFFFFFFFu;
    }
    GroupMemoryBarrierWithGroupSync();
    return st;
}

// Pass 2 for the chunk whose chunkTokens records (output range [chunkOut0, chunkOutEnd), every token
// >= 1 byte) are in groupshared. Writes s_pool[kPoolTokOut + (chunkTokens)] itself. All threads, uniform.
void resolveChunk(LzStreams s, uint chunkOut0, uint chunkOutEnd, uint chunkTokens, bool lastChunk,
                  inout ResolveState st, uint tid) {
    if (tid == 0u) s_pool[kPoolTokOut + (chunkTokens)] = chunkOutEnd;
    GroupMemoryBarrierWithGroupSync();

    uint wFirst = chunkOut0 >> 2u;
    uint wLast = (chunkOutEnd - 1u) >> 2u;
    bool tailIsCarry = !lastChunk && (chunkOutEnd & 3u) != 0u;

    ResolveCtx c;
    c.s = s;
    c.chunkOut0 = chunkOut0;
    c.chunkOutEnd = chunkOutEnd;
    c.chunkTokens = chunkTokens;
    c.memLimit = 0u;
    c.oldCarry = s_carry[st.chunkIdx & 1u];

    uint hint = 0u;
    for (uint stepWord = wFirst; stepWord <= wLast; stepWord += kStepWords) {
        c.memLimit = stepWord * 4u;
        uint stamp = st.stepCounter << 4u; // < 2^14 steps per block: no wrap, never 0xFFFFFFFF
        st.stepCounter += 1u;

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
        // Any number of threads publish the same stamp: atomic store (plain concurrent stores of one
        // value are still a data race under the Vulkan memory model).
        uint prevStamp;
        if (pending) InterlockedExchange(s_pendStamp[0], stamp, prevStamp);
        GroupMemoryBarrierWithGroupSync();

        if (s_pendStamp[0] == stamp) {
            // Pointer jumping: chains inside the step are < kStepBytes long, so kStepLog2 + 1 rounds
            // always suffice. Round r reads buffer (r - 1) & 1 and writes buffer r & 1; the stamp
            // slots alternate the same way, so one barrier per round is enough.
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
                if (still) InterlockedExchange(s_pendStamp[r & 1u], stamp + r, prevStamp);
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
                    s_carry[(st.chunkIdx + 1u) & 1u] = v;
                } else {
                    storeDstWord(s, w, v);
                }
            }
        }
        // This step's words are final for the next step / chunk (also protects s_pv reuse).
        workgroupStorageBarrier();
    }
    st.chunkIdx += 1u;
}

// ---------------------------------------------------------------------------------------------
// Parallel Fast payload (ParallelFastBlockHeader + streams) -> destination. Returns the same status
// in every thread. outSize <= kParallelMaxBlockBytes, and the destination range holds alignUp4(outSize).
// ---------------------------------------------------------------------------------------------
uint decodeParallelFastPayload(uint payloadOff, uint payloadSize, bool dstScratch, uint dstBase, uint outSize,
                               uint tid) {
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
    // outSize <= 2^18 + 4096: every bound below keeps all sums < 2^22.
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

    LzStreams s;
    s.dstScratch = dstScratch;
    s.dstBase = dstBase;
    s.litScratch = false;
    s.litPtr = ext8Ptr + ext8Count;

    bool useWave = warpsAreSubgroups(tid);
    uint lane = tid & 31u;
    ResolveState rs = beginResolve(tid);

    uint tokBase = 0u;
    uint ext8Base = 0u;
    uint ext16Base = 0u;
    uint offBase = 0u;
    uint litBase = 0u;
    uint outBase = 0u;
    uint err = 0u;

    while (tokBase < tokenCount) {
        uint chunkTokens = min(kTokensPerChunk, tokenCount - tokBase);
        uint chunkOut0 = outBase;

        // Preload (one round of independent loads). Every loaded word holds at least one byte of its
        // stream, which lies inside the validated payload.
        uint tokStart = tokensPtr + tokBase;
        uint tokA = tokStart & ~3u;
        uint tokWords = (tokStart + chunkTokens - tokA + 3u) >> 2u;                          // <= 129
        uint ext8Avail = min(2u * chunkTokens, ext8Count - ext8Base);
        uint ext8Start = ext8Ptr + ext8Base;
        uint ext8A = ext8Start & ~3u;
        uint ext8Words = ext8Avail == 0u ? 0u : (ext8Start + ext8Avail - ext8A + 3u) >> 2u;  // <= 257
        uint offAvail = min(chunkTokens, matchCount - offBase);
        uint offStart = offsetsPtr + offBase * offsetWidth;
        uint offA = offStart & ~3u;
        uint offWords = offAvail == 0u ? 0u : (offStart + offAvail * offsetWidth - offA + 3u) >> 2u; // <= 385
        for (uint i = tid; i < tokWords; i += kThreads) s_pool[kPoolPreA + (i)] = gCompressed.Load(tokA + i * 4u);
        for (uint i = tid; i < ext8Words; i += kThreads) s_pool[kPoolPreB + (i)] = gCompressed.Load(ext8A + i * 4u);
        for (uint i = tid; i < offWords; i += kThreads) s_pool[kPoolPreC + (i)] = gCompressed.Load(offA + i * 4u);
        uint ext8Chunk0 = ext8Base;
        uint offChunk0 = offBase;
        GroupMemoryBarrierWithGroupSync();

        for (uint r = 0u; r < chunkTokens; r += 32u) {
            uint t = r + lane;
            bool active = t < chunkTokens;
            uint tok = 0u;
            if (active) {
                uint x = tokStart + t;
                tok = preByte(s_pool[kPoolPreA + ((x - tokA) >> 2u)], x);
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
                    if (litExt != 0u) litE = preByte(s_pool[kPoolPreB + ((x - ext8A) >> 2u)], x);
                    x += litExt;
                    if (matExt != 0u) matE = preByte(s_pool[kPoolPreB + ((x - ext8A) >> 2u)], x);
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
                    uint w0 = s_pool[kPoolPreC + (wi)];
                    uint w1 = s_pool[kPoolPreC + (wi + 1u)]; // slack word; only used for bytes inside the preload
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
                    s_pool[kPoolTokOut + (t)] = outStart;
                    s_pool[kPoolTokMatch + (t)] = matchStart;
                    s_pool[kPoolTokLit + (t)] = litSrc;
                    s_pool[kPoolTokOff + (t)] = offset;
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

        resolveChunk(s, chunkOut0, outBase, chunkTokens, tokBase + chunkTokens == tokenCount, rs, tid);
        tokBase += chunkTokens;
    }

    if (err != 0u) return err;
    if (outBase != outSize || litBase != literalCount || offBase != matchCount || ext8Base != ext8Count ||
        ext16Base != ext16Count) {
        return 407u;
    }
    return 0u;
}

// ---------------------------------------------------------------------------------------------
// The four rANS32 sub-streams of a Balanced block, decoded concurrently: warp k (threads 32k..32k+31)
// decodes stream k with its 32 interleaved states. Same validation and error codes as
// CyFoldShared::decodeRans32Substream; the tables are built by the whole workgroup. Stream k writes at
// most alignUp4(expected[k]) bytes at gScratch[dstOff[k]..); expected[k] <= slotBytes is checked here.
// ---------------------------------------------------------------------------------------------
#if defined(CYFOLD_PARALLEL_NEEDS_RANS)
uint ransPool(uint k, uint region) {
    return k * kRansStreamWords + region;
}

// One rANS decode step of lane state `state` with stream k's tables; returns the symbol.
uint ransStep(uint k, inout uint state, inout uint cursor, uint endCur, uint wordsOff, inout uint laneErr,
              uint errCode) {
    uint slot = state & 4095u;
    uint sym = (s_pool[ransPool(k, kRansSlot) + (slot >> 2u)] >> ((slot & 3u) * 8u)) & 0xFFu;
    uint fc = s_pool[ransPool(k, kRansFc) + sym];
    state = (fc & 0xFFFFu) * (state >> 12u) + (slot - (fc >> 16u));
    if (state < cyfold::gpu::kRansStateLowerBound) {
        if (cursor >= endCur) {
            laneErr = errCode;
        } else {
            uint w = cyfold::readU16(gCompressed, wordsOff + cursor * 2u);
            cursor += 1u;
            state = (state << 16u) | w;
        }
    }
    return sym;
}

uint decodeRansStreams4(uint4 subOffs, uint4 subSizes, uint4 dstOffs, uint4 expected, uint slotBytes,
                        bool useWave, uint tid) {
    // ---- Headers (uniform: every thread reads every header).
    uint kind[4];        // 0 = empty, 1 = raw, 2 = single symbol, 3 = table
    uint symbols[4];
    uint actives[4];
    uint tableOffs[4];
    uint statesOffs[4];
    uint countsOffs[4];
    uint wordsOffs[4];
    uint streamBytes[4];
    uint singleSym[4];
    for (uint k = 0u; k < 4u; ++k) {
        kind[k] = 0u;
        symbols[k] = 0u;
        actives[k] = 0u;
        tableOffs[k] = 0u;
        statesOffs[k] = 0u;
        countsOffs[k] = 0u;
        wordsOffs[k] = 0u;
        streamBytes[k] = 0u;
        singleSym[k] = 0u;
        uint subOff = subOffs[k];
        uint subSize = subSizes[k];
        if (subSize < 16u) return 201u;
        uint symbolCount = cyfold::readU32Unaligned(gCompressed, subOff + 0u);
        uint sb = cyfold::readU32Unaligned(gCompressed, subOff + 4u);
        uint activeCount = cyfold::readU32Unaligned(gCompressed, subOff + 8u);
        uint flags = cyfold::readU32Unaligned(gCompressed, subOff + 12u);
        if (symbolCount != expected[k]) return 202u;
        if (symbolCount == 0u) continue;
        if (symbolCount > slotBytes) return 215u;
        symbols[k] = symbolCount;
        if ((flags & cyfold::gpu::kRansFlagRaw) != 0u) {
            if (symbolCount > subSize - 16u) return 203u;
            kind[k] = 1u;
            continue;
        }
        if ((flags & cyfold::gpu::kRansFlagSingleSymbol) != 0u) {
            if (activeCount != 1u || subSize < 20u) return 204u;
            uint entry = cyfold::readU32Unaligned(gCompressed, subOff + 16u);
            if ((entry >> 8u) != cyfold::gpu::kRansProbScale) return 205u;
            singleSym[k] = entry & 0xFFu;
            kind[k] = 2u;
            continue;
        }
        if (activeCount < 2u || activeCount > 256u) return 206u;
        uint wordsRel = 16u + activeCount * 4u + 128u + 64u; // <= 1232
        if (wordsRel > subSize || sb > subSize - wordsRel || (sb & 1u) != 0u) return 207u;
        kind[k] = 3u;
        actives[k] = activeCount;
        tableOffs[k] = subOff + 16u;
        statesOffs[k] = subOff + 16u + activeCount * 4u;
        countsOffs[k] = statesOffs[k] + 128u;
        wordsOffs[k] = subOff + wordsRel;
        streamBytes[k] = sb;
    }

    // ---- Raw / single-symbol streams: plain parallel copies; zero the table streams' lookup tables.
    for (uint k = 0u; k < 4u; ++k) {
        if (kind[k] == 1u) {
            copyRawCompressedToDst(true, subOffs[k] + 16u, dstOffs[k], symbols[k], tid);
        } else if (kind[k] == 2u) {
            uint sym = singleSym[k];
            uint fillWord = sym | (sym << 8u) | (sym << 16u) | (sym << 24u);
            uint words = (symbols[k] + 3u) >> 2u;
            for (uint w = tid; w < words; w += kThreads) gScratch.Store(dstOffs[k] + w * 4u, fillWord);
        } else if (kind[k] == 3u) {
            for (uint i = tid; i < 1280u; i += kThreads) s_pool[ransPool(k, kRansSlot) + i] = 0u;
        }
    }
    if (tid < 4u) s_rTableErr[tid] = 0u;
    if (tid == 0u) s_rErr = 0u;
    GroupMemoryBarrierWithGroupSync();

    // ---- Tables. Thread k validates stream k's sorted (symbol, freq) entries and computes the
    // cumulative frequencies and lane word ranges (<= 256 + 32 iterations); the 4096-slot fills then
    // run on the whole workgroup.
    if (tid < 4u && kind[tid] == 3u) {
        uint k = tid;
        uint err = 0u;
        uint cdf = 0u;
        int prevSym = -1;
        for (uint i = 0u; i < actives[k]; ++i) {
            uint entry = cyfold::readU32Unaligned(gCompressed, tableOffs[k] + i * 4u);
            uint sym = entry & 0xFFu;
            uint freq = entry >> 8u;
            if (int(sym) <= prevSym || freq == 0u || freq >= 4096u || cdf + freq > 4096u) {
                err = 208u;
                break;
            }
            s_pool[ransPool(k, kRansFc) + sym] = freq | (cdf << 16u);
            s_pool[ransPool(k, kRansEcdf) + i] = cdf | (sym << 16u);
            cdf += freq;
            prevSym = int(sym);
        }
        if (err == 0u && cdf != 4096u) err = 209u;
        if (err == 0u) {
            uint totalWords = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                uint wcount = cyfold::readU16(gCompressed, countsOffs[k] + l * 2u);
                s_pool[ransPool(k, kRansLaneOff) + l] = totalWords;
                s_pool[ransPool(k, kRansLaneEnd) + l] = totalWords + wcount;
                totalWords += wcount;
            }
            if (totalWords * 2u != streamBytes[k]) err = 210u;
        }
        s_rTableErr[k] = err;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0u; k < 4u; ++k) {
        uint e = s_rTableErr[k];
        if (e != 0u) {
            GroupMemoryBarrierWithGroupSync(); // uniform: every thread read every s_rTableErr
            return e;
        }
    }
    // Slot fill: one packed word (4 consecutive slots) per item; entries are sorted by cdf.
    for (uint item = tid; item < 4096u; item += kThreads) {
        uint k = item >> 10u;
        if (kind[k] != 3u) continue;
        uint w = item & 1023u;
        uint slot0 = w * 4u;
        uint lo = 0u;
        uint hi = actives[k];
        while (hi - lo > 1u) {
            uint mid = (lo + hi) >> 1u;
            if ((s_pool[ransPool(k, kRansEcdf) + mid] & 0xFFFFu) <= slot0) lo = mid; else hi = mid;
        }
        uint packed = 0u;
        uint e = lo;
        for (uint b = 0u; b < 4u; ++b) {
            uint slot = slot0 + b;
            while (e + 1u < actives[k] && (s_pool[ransPool(k, kRansEcdf) + e + 1u] & 0xFFFFu) <= slot) e += 1u;
            packed |= ((s_pool[ransPool(k, kRansEcdf) + e] >> 16u) & 0xFFu) << (b * 8u);
        }
        s_pool[ransPool(k, kRansSlot) + w] = packed;
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Decode: warp k owns stream k.
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    bool mine = warp < 4u && kind[min(warp, 3u)] == 3u;
    uint k = min(warp, 3u);
    uint state = 0u;
    uint cursor = 0u;
    uint endCur = 0u;
    uint laneErr = 0u;
    uint wordsOff = wordsOffs[k];
    uint dstOff = dstOffs[k];
    uint myRounds = mine ? (symbols[k] >> 5u) : 0u;
    uint myRem = mine ? (symbols[k] & 31u) : 0u;
    if (mine) {
        state = cyfold::readU32Unaligned(gCompressed, statesOffs[k] + lane * 4u);
        cursor = s_pool[ransPool(k, kRansLaneOff) + lane];
        endCur = s_pool[ransPool(k, kRansLaneEnd) + lane];
        laneErr = (state < cyfold::gpu::kRansStateLowerBound) ? 211u : 0u;
    }
    uint packLaneBase = (lane & 7u) * 4u;

    if (useWave) {
        // Each warp is one 32-lane subgroup: barrier-free shuffle pack inside the warp.
        if (mine) {
            for (uint r = 0u; r < myRounds; ++r) {
                uint sym = 0u;
                if (laneErr == 0u) sym = ransStep(k, state, cursor, endCur, wordsOff, laneErr, 212u);
                uint b0 = WaveReadLaneAt(sym, packLaneBase + 0u);
                uint b1 = WaveReadLaneAt(sym, packLaneBase + 1u);
                uint b2 = WaveReadLaneAt(sym, packLaneBase + 2u);
                uint b3 = WaveReadLaneAt(sym, packLaneBase + 3u);
                if (lane < 8u) {
                    gScratch.Store(dstOff + r * 32u + lane * 4u, b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
                }
            }
        }
    } else {
        // Groupshared pack; the round loop is uniform (the longest stream's round count).
        uint maxRounds = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            if (kind[j] == 3u) maxRounds = max(maxRounds, symbols[j] >> 5u);
        }
        for (uint r = 0u; r < maxRounds; ++r) {
            bool act = mine && r < myRounds;
            uint sym = 0u;
            if (act && laneErr == 0u) sym = ransStep(k, state, cursor, endCur, wordsOff, laneErr, 212u);
            if (act) s_pool[ransPool(k, kRansLaneBytes) + lane] = sym;
            GroupMemoryBarrierWithGroupSync();
            if (act && lane < 8u) {
                uint base = ransPool(k, kRansLaneBytes) + lane * 4u;
                uint packed = s_pool[base] | (s_pool[base + 1u] << 8u) | (s_pool[base + 2u] << 16u) |
                              (s_pool[base + 3u] << 24u);
                gScratch.Store(dstOff + r * 32u + lane * 4u, packed);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // Tails (uniform: every thread takes part in the barriers).
    {
        uint sym = 0u;
        if (mine && lane < myRem && laneErr == 0u) sym = ransStep(k, state, cursor, endCur, wordsOff, laneErr, 213u);
        if (mine) s_pool[ransPool(k, kRansLaneBytes) + lane] = sym;
        GroupMemoryBarrierWithGroupSync();
        uint tailWords = (myRem + 3u) >> 2u;
        if (mine && lane < tailWords) {
            uint base = ransPool(k, kRansLaneBytes) + lane * 4u;
            uint packed = s_pool[base] | (s_pool[base + 1u] << 8u) | (s_pool[base + 2u] << 16u) |
                          (s_pool[base + 3u] << 24u);
            gScratch.Store(dstOff + myRounds * 32u + lane * 4u, packed);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (mine && laneErr == 0u && (cursor != endCur || state != cyfold::gpu::kRansStateLowerBound)) laneErr = 214u;
    if (laneErr != 0u) InterlockedMax(s_rErr, laneErr);
    // Storage barrier: the decoded symbols are read by every thread afterwards (and the pool is reused).
    workgroupStorageBarrier();
    uint err = s_rErr;
    GroupMemoryBarrierWithGroupSync();
    return err;
}
#endif

// ---------------------------------------------------------------------------------------------
// Repeat-offset state scan (Balanced). Each sequence maps the state (rep0, rep1, rep2) by a function
// whose slots are either an input slot index (0..2) or a constant (kRepConst | offset). Such functions
// compose associatively, so the state before every sequence is an exclusive scan over the round.
// ---------------------------------------------------------------------------------------------
static const uint kRepConst = 0x80000000u;

uint repSlot(uint f, uint3 state) {
    if ((f & kRepConst) != 0u) return f & 0xFFFFFFu;
    return f == 0u ? state.x : (f == 1u ? state.y : state.z);
}

uint3 repApply(uint3 f, uint3 state) {
    return uint3(repSlot(f.x, state), repSlot(f.y, state), repSlot(f.z, state));
}

// later o earlier (apply `earlier` first).
uint composeSlot(uint laterSlot, uint3 earlier) {
    if ((laterSlot & kRepConst) != 0u) return laterSlot;
    return laterSlot == 0u ? earlier.x : (laterSlot == 1u ? earlier.y : earlier.z);
}

uint3 repCompose(uint3 later, uint3 earlier) {
    return uint3(composeSlot(later.x, earlier), composeSlot(later.y, earlier), composeSlot(later.z, earlier));
}

// Exclusive scan of lane functions; returns the composed prefix for this lane and `total` for the round.
uint3 repExclusiveScan(uint3 f, uint tid, bool useWave, out uint3 total) {
    uint lane = tid & 31u;
    uint3 identity = uint3(0u, 1u, 2u);
    if (useWave) {
        uint3 inc = f;
        for (uint d = 1u; d < 32u; d <<= 1u) {
            uint src = lane >= d ? lane - d : lane;
            uint3 o = uint3(WaveReadLaneAt(inc.x, src), WaveReadLaneAt(inc.y, src), WaveReadLaneAt(inc.z, src));
            if (lane >= d) inc = repCompose(inc, o);
        }
        total = uint3(WaveReadLaneAt(inc.x, 31u), WaveReadLaneAt(inc.y, 31u), WaveReadLaneAt(inc.z, 31u));
        uint prev = lane > 0u ? lane - 1u : 0u;
        uint3 ex = uint3(WaveReadLaneAt(inc.x, prev), WaveReadLaneAt(inc.y, prev), WaveReadLaneAt(inc.z, prev));
        return lane > 0u ? ex : identity;
    }
    if (tid < 32u) {
        s_rep[tid] = f.x;
        s_rep[32u + tid] = f.y;
        s_rep[64u + tid] = f.z;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1u; d < 32u; d <<= 1u) {
        uint3 mine = uint3(s_rep[lane], s_rep[32u + lane], s_rep[64u + lane]);
        uint3 res = mine;
        if (lane >= d) {
            uint3 o = uint3(s_rep[lane - d], s_rep[32u + lane - d], s_rep[64u + lane - d]);
            res = repCompose(mine, o);
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < 32u) {
            s_rep[tid] = res.x;
            s_rep[32u + tid] = res.y;
            s_rep[64u + tid] = res.z;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    total = uint3(s_rep[31], s_rep[63], s_rep[95]);
    uint3 ex = identity;
    if (lane > 0u) ex = uint3(s_rep[lane - 1u], s_rep[32u + lane - 1u], s_rep[64u + lane - 1u]);
    GroupMemoryBarrierWithGroupSync();
    return ex;
}

#if defined(CYFOLD_PARALLEL_NEEDS_RANS)
bool parallelBalancedSliceOk(uint off, uint sz, uint total) {
    return off >= 48u && off <= total && sz <= total - off;
}

// ---------------------------------------------------------------------------------------------
// Parallel Balanced payload (BalancedBlockHeader + 4 rANS32 streams + extra bytes with 24-bit
// extensions) -> destination, using scratch slots 0..3 of [scratchBase, + 4 * slotBytes). The
// destination must not overlap those slots. Returns the same status in every thread.
// ---------------------------------------------------------------------------------------------
uint decodeParallelBalancedPayload(uint payloadOff, uint payloadSize, uint scratchBase, uint slotBytes,
                                   bool dstScratch, uint dstBase, uint outSize, uint tid) {
    if (payloadSize < 48u) return 301u;
    if (outSize > slotBytes) return 314u;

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

    if (litCount > outSize || trailingLitLen > litCount || seqCount > outSize) return 302u;
    if (!parallelBalancedSliceOk(offLit, szLit, payloadSize) || !parallelBalancedSliceOk(offLL, szLL, payloadSize) ||
        !parallelBalancedSliceOk(offML, szML, payloadSize) || !parallelBalancedSliceOk(offOC, szOC, payloadSize)) {
        return 303u;
    }
    uint padOC = (4u - (szOC & 3u)) & 3u;
    uint afterOC = payloadSize - offOC - szOC; // no underflow after the slice checks
    if (padOC > afterOC) return 304u;
    uint offExtra = offOC + szOC + padOC;
    if (extraSize > payloadSize - offExtra) return 304u;

    uint scLit = scratchBase;
    uint scLL = scratchBase + slotBytes;
    uint scML = scratchBase + 2u * slotBytes;
    uint scOC = scratchBase + 3u * slotBytes;

    bool useWave = warpsAreSubgroups(tid);
    uint err = decodeRansStreams4(
        uint4(payloadOff + offLit, payloadOff + offLL, payloadOff + offML, payloadOff + offOC),
        uint4(szLit, szLL, szML, szOC), uint4(scLit, scLL, scML, scOC), uint4(litCount, seqCount, seqCount, seqCount),
        slotBytes, useWave, tid);
    if (err != 0u) return err;

    LzStreams s;
    s.dstScratch = dstScratch;
    s.dstBase = dstBase;
    s.litScratch = true;
    s.litPtr = scLit;

    uint extraPtr = payloadOff + offExtra;
    uint lane = tid & 31u;
    ResolveState rs = beginResolve(tid);

    // Tokens: seqCount sequences, then the trailing literal run as a literal-only token.
    uint tokenCount = seqCount + (trailingLitLen > 0u ? 1u : 0u);
    uint tokBase = 0u;
    uint extraBase = 0u;
    uint litBase = 0u;
    uint outBase = 0u;
    uint3 rep = uint3(1u, 4u, 8u);

    while (tokBase < tokenCount) {
        uint chunkTokens = min(kTokensPerChunk, tokenCount - tokBase);
        uint chunkOut0 = outBase;

        // Preload the chunk's three code bytes per sequence (scratch slots written by the rANS pass).
        uint seqInChunk = tokBase < seqCount ? min(chunkTokens, seqCount - tokBase) : 0u;
        uint codeWords = seqInChunk == 0u ? 0u : (((scLL + tokBase) & 3u) + seqInChunk + 3u) >> 2u; // <= 129
        uint llA = (scLL + tokBase) & ~3u;
        uint mlA = (scML + tokBase) & ~3u;
        uint ocA = (scOC + tokBase) & ~3u;
        for (uint i = tid; i < codeWords; i += kThreads) {
            s_pool[kPoolPreA + (i)] = gScratch.Load(llA + i * 4u);
            s_pool[kPoolPreB + (i)] = gScratch.Load(mlA + i * 4u);
            s_pool[kPoolPreC + (i)] = gScratch.Load(ocA + i * 4u);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint r = 0u; r < chunkTokens; r += 32u) {
            uint t = r + lane;
            bool active = t < chunkTokens;
            uint g = tokBase + t;
            bool isSeq = active && g < seqCount;
            bool isTrail = active && g == seqCount; // only exists when trailingLitLen > 0

            uint ll = 0u;
            uint ml = 0u;
            uint oc = 0u;
            if (isSeq) {
                // Slots are 4-byte aligned multiples of slotBytes, so the three streams share alignment.
                uint xi = ((scLL + g) - llA) >> 2u;
                uint sh = ((scLL + g) & 3u) * 8u;
                ll = (s_pool[kPoolPreA + (xi)] >> sh) & 0xFFu;
                ml = (s_pool[kPoolPreB + (xi)] >> sh) & 0xFFu;
                oc = (s_pool[kPoolPreC + (xi)] >> sh) & 0xFFu;
            }
            uint exLL = (isSeq && ll == 255u) ? 3u : 0u;
            uint exML = (isSeq && ml == 255u) ? 3u : 0u;
            uint exOC = isSeq ? (oc == 255u ? 3u : (oc >= 195u ? 1u : 0u)) : 0u;
            uint exTotal = 0u;
            uint ex = extraBase + exclusiveScan(exLL + exML + exOC, tid, useWave, exTotal); // extraBase <= 9 * 2^18

            bool bad = false;
            if (exLL + exML + exOC > 0u && ex + exLL + exML + exOC > extraSize) bad = true;

            uint litLen = 0u;
            uint matchLen = 0u;
            uint litOffset = 0u; // explicit offset (oc >= 3)
            if (isTrail) litLen = trailingLitLen;
            if (isSeq && !bad) {
                litLen = (ll == 255u) ? 255u + readU24(gCompressed, extraPtr + ex) : ll;
                matchLen = (ml == 255u) ? 258u + readU24(gCompressed, extraPtr + ex + exLL) : ml + 3u;
                uint xo = extraPtr + ex + exLL + exML;
                if (oc >= 3u && oc <= 194u) litOffset = oc - 2u;
                else if (oc >= 195u && oc <= 254u) litOffset = 193u + ((oc - 195u) << 8u) + cyfold::readU8(gCompressed, xo);
                else if (oc == 255u) litOffset = readU24(gCompressed, xo);
            }

            // Repeat-offset state before this sequence (identity for non-sequence lanes).
            uint3 f = uint3(0u, 1u, 2u);
            if (isSeq) {
                if (oc == 1u) f = uint3(1u, 0u, 2u);
                else if (oc == 2u) f = uint3(2u, 0u, 1u);
                else if (oc >= 3u) f = uint3(kRepConst | litOffset, 0u, 1u);
            }
            uint3 repTotal = uint3(0u, 1u, 2u);
            uint3 before = repApply(repExclusiveScan(f, tid, useWave, repTotal), rep);
            uint offset = 0u;
            if (isSeq) offset = oc == 0u ? before.x : (oc == 1u ? before.y : (oc == 2u ? before.z : litOffset));

            if (!active || bad) {
                litLen = 0u;
                matchLen = 0u;
            }
            // litLen, matchLen <= 258 + 2^24: 32-lane totals < 2^30, all sums below < 2^31.
            uint totLit = 0u;
            uint litPre = exclusiveScan(litLen, tid, useWave, totLit);
            uint totMatch = 0u;
            uint matchPre = exclusiveScan(matchLen, tid, useWave, totMatch);
            uint outStart = outBase + litPre + matchPre;
            uint matchStart = outStart + litLen;
            uint litSrc = litBase + litPre;
            if (active && !bad) {
                if (litSrc + litLen > litCount || matchStart + matchLen > outSize) bad = true;
                if (isSeq && (offset == 0u || offset > matchStart)) bad = true;
                if (tid < 32u) {
                    s_pool[kPoolTokOut + (t)] = outStart;
                    s_pool[kPoolTokMatch + (t)] = matchStart;
                    s_pool[kPoolTokLit + (t)] = litSrc;
                    s_pool[kPoolTokOff + (t)] = isSeq ? offset : 0u;
                }
            }

            extraBase += exTotal;
            litBase += totLit;
            outBase += totLit + totMatch;
            rep = repApply(repTotal, rep);
            if (anyLane(bad, tid, useWave)) {
                err = 305u;
                break;
            }
            if (extraBase > extraSize || litBase > litCount || outBase > outSize) {
                err = 306u;
                break;
            }
        }
        if (err != 0u) break;

        resolveChunk(s, chunkOut0, outBase, chunkTokens, tokBase + chunkTokens == tokenCount, rs, tid);
        tokBase += chunkTokens;
    }

    if (err != 0u) return err;
    if (outBase != outSize || litBase != litCount || extraBase != extraSize) return 313u;
    return 0u;
}
#endif // CYFOLD_PARALLEL_NEEDS_RANS
