#include <cstdint>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

int main() {
    // Synthetic 4096-block (64 KB) BC7 mode-6 texture payload.
    std::vector<uint8_t> bc7(4096u * 16u, 0u);
    for (size_t i = 0u; i < 4096u; ++i) {
        uint8_t* b = bc7.data() + i * 16u;
        const uint64_t r0 = (40u + ((i / 4u) & 31u)) & 127u;
        const uint64_t r1 = (r0 > 4u) ? (r0 - 4u) : 0u;
        const uint64_t lo = 0x40ULL | (r0 << 7u) | (r1 << 14u) | (50ULL << 21u) | (46ULL << 28u) |
                            (60ULL << 35u) | (58ULL << 42u) | (127ULL << 49u) | (127ULL << 56u);
        const uint64_t hi = 0x123456789ABCDEF0ULL ^ ((static_cast<uint64_t>(i & 3u)) * 0x0101010101010101ULL);
        for (int k = 0; k < 8; ++k) {
            b[k] = static_cast<uint8_t>((lo >> (k * 8)) & 0xFFu);
            b[8 + k] = static_cast<uint8_t>((hi >> (k * 8)) & 0xFFu);
        }
    }

    cyfold::CompressOptions lossless{};
    lossless.profile = cyfold::Profile::Texture;
    lossless.textureFormat = cyfold::TextureFormat::BC7;
    lossless.rdoLambda = 0.0f;

    auto cLossless = cyfold::compress(bc7, lossless).value();

    cyfold::CompressOptions rdo = lossless;
    rdo.rdoLambda = 1.5f;
    auto cRdo = cyfold::compress(bc7, rdo).value();
    auto dRdo = cyfold::decompress(cRdo).value();
    const auto q = cyfold::evaluateTextureQuality(cyfold::TextureFormat::BC7, bc7, dRdo);

    std::cout << "BC7 64KB -> Lossless: " << cLossless.size()
              << " B | RDO (lambda=1.5): " << cRdo.size()
              << " B | PSNR: " << q.psnrDb << " dB\n";
    return 0;
}
