---
id: tracing
title: Debugging with CyInsightLib
description: Capture CyFold CPU work, worker threads, metrics, errors and Vulkan durations.
section: Integration
parent: integration
order: 55
revision: 1
---

## Enable instrumentation {#build}

CyFold can emit events into an application's CyInsightLib session. Set `CYFOLD_TRACE=ON` to compile the instrumentation. The default is OFF: scopes and their arguments are removed, and the build needs no CyInsightLib headers, runtime or network access.

```sh
cmake --preset windows-msvc-gpu -DCYFOLD_TRACE=ON -DCYFOLD_SLANG_DIR="<slang-sdk>"
cmake --build --preset windows-msvc-gpu
```

Replace `<slang-sdk>` with your SDK directory; a CPU-only build can use `windows-msvc-release` instead. The trace switch is independent of Debug/Release optimization. Configure a separate build directory when you want to keep both variants.

The build first reuses `CyInsightLib::CyInsightLib` if the parent application provides it, then tries an installed CyInsightLib 0.1.0 package. Otherwise it fetches the official GitHub repository at revision `fc67532b4e4d4a848820e537b594ccb003ef3895` and builds one shared runtime. Access to this private repository uses your usual Git credential manager. No credentials belong in CMake files or URLs.

To configure offline with local sources, set `FETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB`; alternatively supply an installed package in `CMAKE_PREFIX_PATH`. CyFold does not modify or instrument CyKive, volk, Vulkan-Headers or CyInsightLib itself.

## Capture the CLI {#cli}

Place `--trace` before the command in a trace-enabled CLI:

```sh
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace compress.cytrace compress input.bin sample.cyfold --profile balanced --threads 4
build/windows-msvc-gpu/Release/cyfold_cli.exe --trace gpu.cytrace verify-gpu sample.cyfold --shaders build/windows-msvc-gpu/shaders
```

Open the resulting `.cytrace` file in a CyInsight version supporting CyInsightLib captures. Without `--trace`, the CLI does not start a session. An OFF build rejects `--trace` with an explanation. If a capture cannot start, the CLI reports the problem and still executes the compression or decoding command. Trace output is separate from compressed data; use distinct output paths.

Captures contain function/site metadata, volumes, timing and error messages. They do not copy the compressed or decoded payload. A bounded trace buffer can lose events on a very large workload; the CLI reports dropped or oversized events when present.

## Application-owned sessions {#host}

Libraries never create a session or open a capture file. Your executable starts one shared session and stops it after all measured calls finish and application workers are joined. Public CyFold headers stay free of instrumentation; downstream libraries choose their own policy.

```cpp
#include <CyInsightLib/CyInsight.hpp>
#include <cyfold/CyFold.h>
#include <iostream>
#include <vector>

int main() {
    cyi::Session session;
    cyi::Config config;
    config.file = "application.cytrace";
    std::string error;
    if (!session.Start(config, error)) std::cerr << error << '\n';
    bool ok;
    {
        CYI_THREAD_NAME("Application");
        CYI_SCOPE("Application.Compress");
        std::vector<uint8_t> data(4096, 42);
        ok = cyfold::compress(data).isOk();
    }
    session.Stop();
    return ok ? 0 : 1;
}
```

Link both `CyFold::Core` and the same `CyInsightLib::CyInsightLib` target. A root application should provide the runtime before adding CyFold, as described in the [CyInsightLib integration guide](https://github.com/MrMybal/CyInsightLib/blob/main/docs/Integration.md). Use one compatible shared runtime for an executable with DLLs/plugins. Keep compiler, architecture and C/C++ runtime settings compatible. Windows builds of CyFold's executables copy the shared runtime beside them; downstream applications deploy that same DLL once. Linux/Android deployments likewise resolve a single compatible shared library.

An installed instrumented CyFold package reports `CyFold_TRACE_ENABLED=ON` and resolves the common CyInsightLib package, or reuses the host's existing target. CyFold does not install a private dependency runtime. Rebuild with OFF to remove instrumentation from a previously instrumented static library.

## Events and interpretation {#events}

CPU scopes cover frame inspection, compression/decompression, block codecs and filters, rANS, worker jobs, GPU planning, Vulkan initialization/decompression, the CyKive adapter implementation and CLI file operations. Metrics include input/output bytes, blocks, jobs, dispatches, scratch allocation and GPU kernel milliseconds. Invalid frame inspection, Vulkan API/validation errors and failed CLI commands emit logs.

Vulkan GPU zones use the existing device timestamp queries. They remain explicitly uncalibrated against the CPU clock; a host-call scope is not a GPU execution duration. With benchmark repeats, the GPU zone spans the submitted repeated work and the kernel-millisecond value is the average per repetition. Devices without timestamp support still produce CPU scopes. The integration does not add tracing to Slang shaders or third-party code.
