# CyFold Version History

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
