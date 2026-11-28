# CyFold Version History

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
