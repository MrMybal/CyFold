# Texture Stream-Split & Offline RDO

## Lossless Stream-Split (`rdoLambda == 0.0f`)
Each BCn / ASTC texture block is split into homogeneous sub-streams before `Balanced (rANS32 + LZ77)` compression, then reassembled in parallel on GPU (`DecodeTexture.slang`) directly into VRAM:
- **BC1 (8B)**: `[4B RGB565 endpoints]` + `[4B 2-bit indices]`
- **BC4 (8B)**: `[2B alpha endpoints]` + `[6B 3-bit indices]`
- **BC5 (16B)**: `[4B R+G endpoints]` + `[6B R indices]` + `[6B G indices]`
- **BC7 (16B)**: `[2B mode+partition]` + `[4B endpoints lo]` + `[4B endpoints hi]` + `[6B indices]`
- **ASTC (16B)**: `[4B mode+CEM header]` + `[6B endpoints]` + `[6B weight grid]`

## Offline RDO (`rdoLambda > 0.0f`)
When cooking textures offline, setting `rdoLambda > 0.0f` (e.g. `0.5f .. 2.0f`) runs a deterministic local-window Rate-Distortion Optimization pre-conditioner:
- Evaluates full-block reuse and endpoint reuse (with optimal index re-quantization for BC1/BC4/BC5) within a 32-block sliding window against luminance-weighted perceptual MSE (`0.299*dR² + 0.587*dG² + 0.114*dB²`).
- **Guaranteed non-regression**: per-block size comparison ensures RDO is committed only when it strictly shrinks the block vs lossless; otherwise the lossless block is retained.
- **Integrity & GPU Parity**: XXH64 block/frame checksums are computed over the exact post-RDO BCn blocks, so both CPU and GPU (`DecodeTexture.slang`) produce **100% bit-identical** decompressed textures ready for Vulkan sampling.
