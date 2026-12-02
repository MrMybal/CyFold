#pragma once

// Implementation-only instrumentation: public headers keep the same ABI and
// consumers choose their own tracing policy. OFF builds need no external headers.
#ifndef CYFOLD_TRACE_ENABLED
#define CYFOLD_TRACE_ENABLED 0
#endif

#if CYFOLD_TRACE_ENABLED
#include <CyInsightLib/Macros.hpp>
#if !CYINSIGHTLIB_ENABLED
#error "CYFOLD_TRACE requires a CyInsightLib runtime with CYINSIGHTLIB_ENABLED=ON"
#endif

namespace cyfold::trace {
CYI_VALUE_DEFINE(compressInputBytes, "CyFold.Compress.InputBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(compressOutputBytes, "CyFold.Compress.OutputBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(decompressInputBytes, "CyFold.Decompress.InputBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(decompressOutputBytes, "CyFold.Decompress.OutputBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(blockCount, "CyFold.Frame.BlockCount", "blocks", UInt64);
CYI_VALUE_DEFINE(jobCount, "CyFold.Jobs.Count", "jobs", UInt64);
CYI_VALUE_DEFINE(dispatchCount, "CyFold.GPU.DispatchCount", "dispatches", UInt64);
CYI_VALUE_DEFINE(scratchBytes, "CyFold.GPU.ScratchBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(gpuKernelMs, "CyFold.GPU.Kernel", "ms", Double);
} // namespace cyfold::trace

#define CYFOLD_TRACE_SCOPE(name) CYI_SCOPE(name)
#define CYFOLD_TRACE_VALUE(metric, value) CYI_VALUE_SET(::cyfold::trace::metric, value)
#define CYFOLD_TRACE_THREAD_NAME(name) CYI_THREAD_NAME(name)
#define CYFOLD_TRACE_LOG(level, category, message) CYI_LOG(level, category, message)
#define CYFOLD_TRACE_GPU_ZONE(name, queue, frame, begin, end) CYI_GPU_ZONE(name, queue, frame, begin, end)
#else
#define CYFOLD_TRACE_SCOPE(...) ((void)0)
#define CYFOLD_TRACE_VALUE(...) ((void)0)
#define CYFOLD_TRACE_THREAD_NAME(...) ((void)0)
#define CYFOLD_TRACE_LOG(...) ((void)0)
#define CYFOLD_TRACE_GPU_ZONE(...) ((void)0)
#endif
