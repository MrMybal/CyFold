#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

int main() {
    std::vector<uint8_t> asset(256u * 1024u);
    for (size_t i = 0u; i < asset.size(); ++i) {
        asset[i] = static_cast<uint8_t>((i / 16u + (i % 16u) * 3u) & 0xFFu);
    }

    cyfold::CompressOptions opts{};
    opts.profile = cyfold::Profile::Balanced;
    opts.level = 5u;
    opts.blockSize = 65536u;
    opts.maxThreads = 4u;

    auto frame = cyfold::compress(asset, opts);
    if (!frame.isOk()) {
        std::cerr << "Compress failed: " << frame.status().toString() << "\n";
        return 1;
    }

    auto info = cyfold::inspectFrame(frame.value()).value();
    std::cout << "Compressed " << asset.size() << " -> " << frame.value().size()
              << " bytes across " << info.blockCount << " independent 64KB blocks.\n";

    // Random-access stream block #2 directly without decoding blocks 0 or 1.
    std::vector<uint8_t> block2(info.blockSize);
    auto bres = cyfold::decompressBlock(frame.value(), 2u, block2);
    if (!bres.isOk()) {
        std::cerr << "decompressBlock failed: " << bres.status().toString() << "\n";
        return 1;
    }
    const bool ok = std::memcmp(block2.data(), asset.data() + 2u * 65536u, bres.value()) == 0;
    std::cout << "Random-access block #2 verified: " << (ok ? "OK" : "MISMATCH") << "\n";
    return ok ? 0 : 1;
}
