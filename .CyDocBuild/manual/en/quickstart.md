---
id: quickstart
title: Build and first compression
description: Build the library and restore a file with the command-line tool.
section: Guides
parent: overview
order: 10
revision: 2
previous: overview
next: profiles
---

## Build from source {#build}

You need CMake 3.24+ and a C++20 compiler. The Windows presets use Visual Studio 2022 with its C++ workload. The Unix preset uses Ninja and GCC or Clang. Slang and Vulkan are optional for a CPU-only build. Default builds (`CYFOLD_TRACE=OFF`) configure without dependency downloads. [Optional tracing](doc:tracing#build) can fetch CyInsightLib when no shared target or package is supplied.

```sh
git clone https://github.com/MrMybal/CyFold.git
cd CyFold
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
```

The CLI is `build/windows-msvc-release/Release/cyfold_cli.exe`. On Unix:

```sh
cmake --preset unix-release
cmake --build --preset unix-release
```

The Unix executable is `build/unix-release/cyfold_cli`. Platform presets describe build configurations; they are not downloadable platform packages. The Python helper `python scripts/build.py --preset windows-msvc-release` can also locate CMake in a standard Visual Studio installation.

## Compress and restore {#cli}

Run these commands from the repository root with an existing file named `input.bin`:

```sh
build/windows-msvc-release/Release/cyfold_cli.exe compress input.bin sample.cyfold --profile balanced --level 5 --threads 4
build/windows-msvc-release/Release/cyfold_cli.exe inspect sample.cyfold
build/windows-msvc-release/Release/cyfold_cli.exe decompress sample.cyfold restored.bin
```

Compression creates `sample.cyfold`. Inspection prints profile, block size, block count and checksums. Decompression creates `restored.bin`. With this lossless profile it must match the input byte for byte. Output paths are written directly, so choose files you intend to replace.

## Options {#options}

| Option | Values and purpose |
| --- | --- |
| `--profile` | `fast`, `balanced`, `structured`, `texture` |
| `--level` | `1..9`; default `5` |
| `--block-size` | `16384`, `32768`, `65536` bytes; default `65536` |
| `--threads` | CPU compression workers; default `1` |
| `--stride` | Structured element width: `2`, `4`, `8`, `16` bytes |
| `--format` | Texture blocks: `bc1`, `bc4`, `bc5`, `bc7`, `astc` |
| `--rdo` | Texture RDO strength; `0` is lossless |

`cyfold_cli bench --size-mb 4` runs a small synthetic benchmark. Its results depend on input and hardware. `verify-gpu sample.cyfold --shaders <spv_dir>` needs the [GPU-enabled build](doc:gpu#build); replace `<spv_dir>` with its compiled shader directory.

## Install the library {#install}

```sh
cmake --install build/windows-msvc-release --config Release --prefix build/install
```

Use this prefix in a consumer’s `CMAKE_PREFIX_PATH`, then [link an exported target](doc:integration#cmake). The installed manual is under `share/doc/CyFold/Documentation`.
