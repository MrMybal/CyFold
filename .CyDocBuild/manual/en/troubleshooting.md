---
id: troubleshooting
title: Troubleshooting
description: Diagnose build discovery, decode failures and GPU setup.
section: Guides
parent: quickstart
order: 70
revision: 3
previous: format
next: licensing
---

## Decode errors {#decode-errors}

| Symptom | Check and remedy |
| --- | --- |
| `LimitExceeded` | Compare expected output size, block count and ratio with `DecodeLimits`. Adjust only the relevant limit for trusted, expected data. |
| `TruncatedInput` or `CorruptedHeader` | Confirm that the complete file was read and the header was not altered. Recover the original input. |
| `ChecksumMismatch` | Treat output as invalid. Check transport and storage; recover an intact frame. |
| `OutputBufferTooSmall` | Inspect the frame and allocate its required output or selected block size. |
| `InvalidBlockIndex` | Use an index in `[0, blockCount)`; an empty frame has no blocks. |
| `CorruptedHeader` on a frame from another tool | Version 1 decoders require directory offset 48, full-size non-final blocks and aligned, ordered payloads. Re-encode with the library encoder. |
| Texture output differs from input | Check whether a positive `rdoLambda` was used; use 0 when exact source-byte restoration is needed. |

Read `result.status().toString()` when a call fails. Successful inspection establishes header/directory validity; it does not prove every compressed payload is valid.

## Build discovery {#build-errors}

If CMake cannot find CyFold, install the library and pass the installation prefix in `CMAKE_PREFIX_PATH`. If the CyKive target is absent, make CyKive discoverable while configuring CyFold and rebuild/install the bridge. The standalone Core target remains available without it.

If `cmake` is not on PATH on Windows, use the CMake executable provided by Visual Studio or `python scripts/build.py`. Unix builds need Ninja for the supplied preset. Android cross-compilation uses `python scripts/build_android.py --ndk <ndk-root>`. Add `--run-on-device` to build the CPU tests, push them to the device connected through adb and run them there.

## GPU setup {#gpu-errors}

If Slang is not found, set `CYFOLD_SLANG_DIR` or `SLANG_DIR` to the SDK containing `slangc`. Point the CLI to the actual directory of compiled `.spv` files. Install a compatible Vulkan driver and verify the device features described in [GPU decompression](doc:gpu#build).

If a block keeps the error value `0xFFFFFFFF`, check that every entry of `plan.dispatches` was executed. If a dispatch reports block errors, reject that output. Check descriptor bindings, uploaded byte count, buffer allocation sizes and synchronization before comparing an intact frame with the CPU decoder. Reduce the batch size if scratch allocations exceed your memory budget.

## Reading the manual {#manual}

Open `Documentation.html` with its complete sibling `DocData` directory present. Search with Ctrl+K, switch between English and French, and use the page tree to navigate. No server or Node.js installation is needed to read the exported manual.
