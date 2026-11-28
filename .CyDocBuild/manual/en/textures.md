---
id: textures
title: Texture blocks and offline RDO
description: Preserve compressed texture blocks or deliberately trade fidelity for size.
section: Guides
parent: profiles
order: 25
revision: 3
---

## Lossless texture storage {#lossless}

Texture input must already contain BC1, BC4, BC5, BC7 or ASTC blocks. CyFold does not encode an image such as PNG into these GPU formats. Choose the matching `textureFormat`; BC1/BC4 blocks contain 8 bytes and BC5/BC7/ASTC blocks contain 16 bytes.

The Texture profile separates each block into homogeneous byte streams before compression. Decoding reconstructs the original block order for upload to a compatible texture resource. The frame does not store image dimensions, mip layout or ASTC footprint: keep that metadata in your application.

```cpp
cyfold::CompressOptions options{};
options.profile = cyfold::Profile::Texture;
options.textureFormat = cyfold::TextureFormat::BC7;
options.rdoLambda = 0.0f;
```

With `rdoLambda = 0`, texture bytes are restored exactly. Use this setting when byte identity with the input is required.

## Optional offline RDO {#rdo}

A positive `rdoLambda` enables rate-distortion preconditioning before storing texture blocks. It can change their contents to improve compression. This is a lossy processing choice, intended for offline cooking after visual review on representative assets.

The implementation considers local block reuse and format-dependent endpoint reuse. It retains a changed candidate only if the compressed block is smaller than its lossless candidate. This size condition does not establish acceptable image quality for your assets.

RDO only changes blocks that the built-in decoders reconstruct exactly: BC1 (including alpha in 3-colour mode), BC4, BC5 and BC7 mode 6. Other BC7 modes and ASTC textures are stored losslessly even with a positive `rdoLambda`. `evaluateTextureQuality` reports differing blocks it cannot measure in `unmeasuredBlocks`.

On shipped game textures, lossless storage gains only a few percent over the Balanced profile; most of the size reduction comes from RDO. For example, Crysis BC1 data went from 2.06× to 2.56× at 45 dB with `rdoLambda = 0.5`.

Checksums cover the selected post-RDO bytes. CPU and GPU decoders reconstruct those same bytes, which may differ from the source texture blocks. Retain the original assets and evaluate the decoded image at the intended sampling conditions before adopting RDO settings.

See [GPU synchronization](doc:gpu#synchronization) before copying decoded blocks into an image.
