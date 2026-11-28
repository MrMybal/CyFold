// CyFold GPU Compute Decoder — parallel-layout Texture profile (docs/ParallelLayout.md).
// Same source as the classic DecodeTexture.slang compiled for the parallel layout: 128 threads per block,
// inner Fast / Balanced payloads decoded by the parallel LZ engine (ParallelLzEngine.slang).
#define CYFOLD_PARALLEL_LAYOUT 1
#include "DecodeTexture.slang"
