<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyFold">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyFold</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.2.0</strong></a><br><strong>Runtime streaming &amp; hardening</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyFold</h1>

A standalone C++20 compression library for asset streaming, numerical arrays and block-compressed textures. Compress on the CPU, then decode the same `.cyfold` frame with CPU SIMD or Slang compute shaders targeting Vulkan 1.3.

> **0.2.0 · Runtime streaming & hardening**
>
> Build from source. Read the [version notes and limitations](VERSION.md) before integrating. An Alpha, Beta or Stable designation has not been established.

## What CyFold does

CyFold splits input into independent 16, 32 or 64 KiB blocks. Restore a complete frame, decode a selected block or prepare a GPU dispatch plan. With tracing OFF (the default), the CPU core has no external library dependencies and CMake configuration performs no network downloads.

| Profile | Intended data | Method |
| --- | --- | --- |
| `Fast` | Runtime streams and snapshots | Split-stream LZ |
| `Balanced` | General assets and metadata | LZ77 with repeat offsets and 32-way interleaved rANS |
| `Structured` | Numerical arrays, SoA attributes and indices | ByteShuffle, DeltaZigZag and BitPackRle |
| `Texture` | Existing BC1/BC4/BC5/BC7/ASTC blocks | Stream splitting with optional offline RDO |
| `Auto` | Mixed asset packs | Per-block choice of raw, Fast, Balanced or Structured, weighing decode speed |

CPU backends include scalar, SSE2, AVX2, AVX-512 and ARM64 NEON where supported; SVE is reserved. Decoders reconstruct identical bytes across backends. Texture RDO is an explicit lossy preprocessing option: use `rdoLambda = 0` to preserve input texture bytes.

XXH64 detects corruption, `DecodeLimits` bounds decoded resources, and independent block assembly keeps compression deterministic across worker counts and platforms. For streaming, parse a frame's directory once and decode any block from its own payload bytes on any thread, without per-block heap allocation. Ratios and throughput depend on the data and hardware.

---

## Installation

Use CMake 3.24+ and a C++20 compiler. The Windows presets require Visual Studio 2022 with C++ tools. The Unix preset uses Ninja and GCC or Clang. Slang and Vulkan are needed only for GPU tools and decoding.

After cloning, open the [bilingual manual](Documentation/Documentation.html#/en/overview) at `Documentation/Documentation.html`, with its complete `DocData/` directory beside it. GitHub displays HTML source; clone or download the directory to use the reader. Reading requires no server or Node.js.

## Source, build and required libraries

```sh
git clone https://github.com/MrMybal/CyFold.git
cd CyFold
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
cmake --install build/windows-msvc-release --config Release --prefix build/install
```

If CMake is not on PATH, `python scripts/build.py --preset windows-msvc-release` can locate the standard Visual Studio installation. On Unix, use `cmake --preset unix-release` and `cmake --build --preset unix-release`.

Try the CLI with an existing `input.bin`:

```sh
build/windows-msvc-release/Release/cyfold_cli.exe compress input.bin sample.cyfold --profile balanced --level 5
build/windows-msvc-release/Release/cyfold_cli.exe inspect sample.cyfold
build/windows-msvc-release/Release/cyfold_cli.exe decompress sample.cyfold restored.bin
```

Point a consumer's `CMAKE_PREFIX_PATH` at the install prefix, then:

```cmake
find_package(CyFold CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE CyFold::Core)
```

Include `cyfold/CyFold.h`. `compress` and `decompress` return checked `Result<T>` values. See the [complete C++ example](Documentation/Documentation.html#/en/cpp-api/round-trip).

<details>
<summary>Optional GPU build and CyKive adapter</summary>

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
ctest --preset windows-msvc-gpu
```

Replace `<slang-sdk>` with a Slang SDK containing `bin/slangc`. Runtime decoding needs a compatible Vulkan 1.3 driver, scalar block layout, synchronization2 and the shader's compute capabilities. `CyFold::VulkanRunner` is a build-tree utility; integrate shader sources and dispatch descriptors into your renderer.

`CyFold::GpuShaders` and `CyFold::CyFold` are exported interfaces. `CyFold_SHADERS_DIR` and `CyFold_SHARED_HEADERS_DIR` locate installed shader inputs. The optional `CyFold::CyKiveCodec` adapter is exported when built with CyKive; provide its prefix in `CMAKE_PREFIX_PATH`, or disable discovery with `-DCYFOLD_BUILD_CYKIVE_BRIDGE=OFF`.

</details>

### Optional CyInsightLib tracing

Configure with `-DCYFOLD_TRACE=ON` to instrument CyFold's own codecs, workers, CLI and Vulkan runner. The build reuses an application-provided or installed CyInsightLib runtime, or fetches the pinned GitHub revision from the [integration guide](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md). Dependencies remain uninstrumented.

```sh
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace capture.cytrace compress input.bin sample.cyfold --profile balanced
```

The CLI owns the optional session; library consumers start their application's shared session. OFF removes the instrumentation and the runtime dependency. See the [tracing guide](Documentation/Documentation.html#/en/tracing) for build, deployment and capture details.

---

## License

CyFold uses the [MIT license](LICENSE), copyright © 2026 MrMybal CyberAlien.

### Third-party components

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.LICENSE.md) | Optional Vulkan runner; not used by Core |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT, per header](third_party/licenses/vulkan-headers.LICENSE.md) | Optional Vulkan runner |
| [CyInsightLib 0.1.0](https://github.com/MrMybal/CyInsightLib) | [MIT](https://github.com/MrMybal/CyInsightLib/blob/fc67532b4e4d4a848820e537b594ccb003ef3895/LICENSE) | Optional shared runtime, only with `CYFOLD_TRACE=ON` |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Documentation reader and generation |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/THIRD_PARTY_NOTICES.txt) | Documentation generation; independent of Core |
| [TypeScript](https://github.com/microsoft/TypeScript) | [Apache-2.0](https://github.com/microsoft/TypeScript/blob/main/LICENSE.txt) | Building the CyDoc toolchain |

Retain the complete notices. The [vendored manifest](third_party/manifest.json) records Vulkan component versions; documentation notices travel with `DocData/`.

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [French manual](Documentation/Documentation.html#/fr/overview)
- [Architecture](docs/Architecture.md) · [Binary format](docs/FormatSpec.md) · [Parallel layout (GPU-parallel LZ)](docs/ParallelLayout.md)
- [GPU integration](docs/GpuDecompression.md) · [Texture RDO](docs/TextureRdo.md)
- [Consumer contracts](docs/ConsumerHandoff.md)
- [Repository](https://github.com/MrMybal/CyFold) · [Issue tracker](https://github.com/MrMybal/CyFold/issues)
