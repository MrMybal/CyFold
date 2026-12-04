# CyFold Version History

## 0.3.1 (2026-12-04)

Validated against the official prefixes of CySkalyr 0.12.0, with CySokl 0.3.1 and CyKive 0.4.1. No interface, format or result change: frames, API and package targets are those of 0.3.0.

- The `CyFold::CyKiveCodec` adapter is found through the sibling CyKive 0.4.1 prefix, whose package accepts CySkalyr 0.12.0 (`SameMajorVersion`); CyFold itself pins no CySkalyr version.

## 0.3.0 (2026-12-04)

Classic-layout frames (the default) are written byte for byte as in 0.2.0 and stay readable both ways. Parallel-layout frames (container version 2) cannot be read by 0.2.0 or older decoders.

- Parallel frame layout for every profile: `CompressOptions::frameLayout = FrameLayout::Parallel` (CLI `--layout parallel`) replaces the 0.2.0 `formatVersion = 2` prototype. Fast, Balanced, Structured, Texture and Auto blocks of up to 256 KiB use whole-block LZ windows (24-bit offsets) and are decoded on the GPU by a 128- or 256-thread workgroup per block: prefix-sum parse, repeat-offset scan, word-parallel resolve with pointer jumping. GPU == CPU bit-exact, with the same validation as the classic decoders. On an RTX 3090 with 64 KiB blocks, a 1 MiB request decodes 2.9–4.3× faster for Fast, Balanced and Texture (1.7–2.3× for Structured), and throughput rises 1.6–4.6× (Fast on C headers: 4.6 → 21.4 GB/s); 256 KiB blocks gain 3–23 % ratio. Measurements: [ParallelLayout.md](docs/ParallelLayout.md).
- API rename: `FrameLayout` / `FrameInfo::layout`, `isValidBlockSizeForLayout`, `maxBlockSizeForLayout`, `encodeParallelFastBlock` / `decodeParallelFastBlock` (`ParallelFastCodec.h`), `encodeParallelBalancedBlock` / `decodeParallelBalancedBlock`; `decodeStructuredBlock` / `decodeTextureBlock` take an optional `FrameLayout`; `GpuDecodeShader::DecodeParallel{Fast,Balanced,Structured,Texture}`, `gpuDecodeShaderForBlock(FrameLayout, mode)`, `gpuScratchBytesPerBlock`, `GpuDispatchPlan::scratchStrideBytes`.
- Parallel-layout GPU decoders:
  - the four rANS streams of a Balanced block are decoded concurrently (one warp each) with workgroup-parallel table builds;
  - Structured BitPackRle and DeltaZigZag inverse filters run on the whole workgroup;
  - every parallel shader also has a 256-thread variant, used automatically where `maxComputeWorkGroupInvocations >= 256` (`VulkanRunnerConfig::parallelWorkgroupSize`, `GpuPlanOptions::parallelWorkgroupSize` and `GpuDispatch::workgroupSize` force or carry the choice).

  On an RTX 3090, a 1 MiB request (64 KiB blocks) now decodes in 0.7–2.0 ms on every profile, 4.4–7.2× faster than the classic layout. Structured goes from 4.6 to 1.2 ms on a half-float render target, and 256 KiB Structured blocks become 2.5–4× faster. The format is unchanged.
- GPU shaders run on any subgroup size (groupshared fallback when subgroups are not 32-lane warps); classic and parallel shaders verified on Mesa lavapipe (8-lane subgroups) as well as on an RTX 3090.
- `VulkanRunnerConfig::benchmarkRepeats` repeats the dispatches in one submission for stable timings; CMake `CYFOLD_PREBUILT_SHADER_DIR` reuses prebuilt SPIR-V when `slangc` is unavailable.
- Fixed: Texture GPU decode of BC4 / BC5 / BC7 / ASTC on Adreno 740 (Meta Quest 3), classic and parallel layouts: the driver miscompiled strided byte reads of the stage buffer; the reassembly now uses aligned word loads only. GPU suites pass on NVIDIA RTX 3090, AMD RDNA2 iGPU, Adreno 740 and lavapipe; `VulkanRunner::subgroupSize()` reports the device subgroup size.
- Fixed: GCC Debug builds with `-Werror` (AVX-512 gather intrinsics, measurement suite warnings).
- Fixed: data race in the parallel-layout GPU decoders. Several threads stored the same value to one groupshared flag (`s_pendStamp`, subgroup-layout flag), which is undefined behaviour under the Vulkan memory model; these stores are now atomic, at no measurable cost. Found by the GPU-assisted validation race detector; both GPU suites now pass the Khronos validation layer (core, synchronization, GPU-assisted) with 0 errors on RTX 3090 and AMD RDNA2.
- Optional tracing (`CYFOLD_TRACE=ON`) pins CyInsightLib 0.1.1: `find_package` / `find_dependency(CyInsightLib 0.1.1)` and fetched revision `bc844721f2c1be0d037cc506be4f7d0d921329a4` (tag `v0.1.1`). CyFold's instrumentation uses it unchanged.
- CyKive adapter discovery: the official CyKive 0.4.1 prefix now exports its CySkalyr adapter, so CyFold also looks in the sibling CySkalyr (0.11.1) and CySokl (0.3.1) prefixes (`build/install` on Windows, `build/install-linux` on Linux). Without them `CyFold::CyKiveCodec` was silently skipped.
- Fixed: a traced Windows build copies the shared CyInsightLib runtime beside the executables once, through one `cyfold_deploy_trace_runtime` target. A POST_BUILD copy per executable let parallel links write the same DLL and fail ("Permission denied").
- Fixed: a traced build under Clang no longer warns on the `__COUNTER__` of CyInsightLib's macros under `-Wpedantic` (C2y extension in Clang 23): CyFold's targets get `-Wno-c2y-extensions` when the compiler knows it.

## 0.2.0 (2026-11-28)

Frames written with `Profile::Auto` (profile id 4) cannot be read by 0.1.0 decoders; all other frames stay readable both ways.

- Security: GPU shaders validate every Structured/Texture/Balanced/Fast field with overflow-safe 32-bit bounds and reject what the CPU rejects (an untrusted `filteredSize` could previously write out of bounds); `VulkanRunner` checks every `VkResult`, handles device loss and verifies XXH64 on readback; dispatch plans are split by block mode and device limits.
- Strict directory validation: `directoryOffset == 48`, full-size non-final blocks, aligned, ordered and non-overlapping payloads.
- Streaming API: `frameDirectoryBytes`, `inspectFrameDirectory`, `decodeBlock`, `decompressBlock(FrameInfo, ...)`, parallel `decompressToBuffer(..., IJobSystem&)`, `DecodeLimits::streaming()`, `releaseThreadDecodeScratch()`.
- Decode speed on real data (one core): Fast about 2.4× faster, Balanced about 2.3× faster, XXH64 about 3.3× faster; no heap allocation per block.
- `Profile::Auto`, `CompressOptions::minSavingsPercent` and `autoSlowerModeMinGainPercent`.
- `DefaultJobSystem` is a persistent pool; task exceptions are rethrown on the caller instead of terminating.
- Fixed: quadratic Balanced optimal parser on long runs, explicit BitPackRle failing on 64 KiB blocks, invalid profiles accepted by `compress`, CLI crashes on bad numeric options and unchecked write errors, AVX-512 detection without AVX2, cross-platform encoder determinism (integer cost models, `-ffp-contract=off`).
- SIMD translation units no longer use `/arch:AVX512` / `-mavx512f`; intrinsic functions are targeted individually.
- Texture RDO accounts for alpha (BC1 3-colour mode, BC7 mode 6) and only modifies exactly decodable blocks (BC1, BC4, BC5, BC7 mode 6); ASTC and other BC7 modes are stored losslessly.
- Branch-free scalar rANS renormalisation (Balanced about 1.6× faster on ARM); CPU suites verified on a Meta Quest 3 with `scripts/build_android.py --run-on-device`.
- CI workflow (Linux GCC/Clang with ASan/UBSan, Windows MSVC, Android cross-compile); Linux GCC 13 suites verified with sanitizers.
- `VulkanRunner` reuses its device and staging buffers across frames.
- Format v2 prototype (opt-in, `CompressOptions::formatVersion = 2`, Fast profile only): FastV2 blocks of up to 256 KiB with 24-bit offsets, decoded by 128 GPU threads per block. On a 32 MB DLL (RTX 3090), GPU decode goes from 5.4 to 18.1 GB/s and a 1 MiB streaming request from 5.2 to 1.3 ms at the same ratio with 64 KiB blocks; 256 KiB blocks gain about 7 % ratio. v1 stays the default and v1 frames decode exactly as before. See [ParallelLayout.md](docs/ParallelLayout.md).

## 0.1.0 (2026-11-28)
- Initial standalone C++20 + Slang GPU-native compression library.
- Container format `.cyfold` v1 (independent 16 KB / 32 KB / 64 KB blocks, 16-byte aligned `BlockDirectory`, XXH64 checksums, random block access).
- 4 specialized profiles: `Fast` (Split-Stream LZ), `Balanced` (LZ77 rep-offsets + Optimal Parser + 32-way interleaved rANS), `Structured` (ByteShuffle 2/4/8/16B + DeltaZigZag + BitPackRle), and `Texture` (BC1/BC4/BC5/BC7/ASTC Stream-Split + optional offline RDO).
- Runtime SIMD dispatch (`scalar`, `sse2`, `avx2`, `avx512`, `neon`) with strict bit-exact parity. SVE is reserved, without a dedicated backend.
- Slang Compute Shaders (`CyFold::GpuShaders`) validated on headless Vulkan 1.3 with bit-exact GPU == CPU parity.
- Optional `CyFold::CyKiveCodec` adapter implementing `cykive::ICompressionCodec`.
- Searchable English/French manual generated with CyDoc 0.2.0 and readable directly from `Documentation/Documentation.html`.

## Availability and limitations

- Initial source publication; no Alpha, Beta or Stable designation has been established.
- Build the library and CLI from source. Platform presets are build configurations, not prebuilt application packages.
- GPU decoding requires Slang-compiled shaders and a compatible Vulkan 1.3 runtime. `CyFold::VulkanRunner` is a build-tree utility, not an installed exported target.
- Texture input must already contain BCn/ASTC blocks. Positive RDO settings can change those input bytes.
- SVE has no dedicated implementation. Cross-compilation alone does not establish device runtime support.
- See the [issue tracker](https://github.com/MrMybal/CyFold/issues) for reported problems. No confirmed issue list is maintained in these notes.
