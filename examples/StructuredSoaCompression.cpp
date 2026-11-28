#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

int main() {
    // Double64 Large World Coordinates (LWC) SoA buffer (Cyprisme / CyOrbe / Cyphys style).
    std::vector<double> coords(16384u);
    for (size_t i = 0u; i < coords.size(); ++i) {
        coords[i] = 6'371'000.0 + static_cast<double>(i) * 0.125 + std::sin(static_cast<double>(i) * 0.01) * 0.02;
    }

    std::span<const uint8_t> bytes(
        reinterpret_cast<const uint8_t*>(coords.data()), coords.size() * sizeof(double));

    cyfold::CompressOptions opts{};
    opts.profile = cyfold::Profile::Structured;
    opts.level = 6u;
    opts.structuredStride = 8u;
    opts.structuredFilterMask = static_cast<uint8_t>(cyfold::StructuredFilter::Auto);

    auto comp = cyfold::compress(bytes, opts);
    if (!comp.isOk()) {
        std::cerr << "Structured compress failed: " << comp.status().toString() << "\n";
        return 1;
    }

    auto dec = cyfold::decompress(comp.value());
    if (!dec.isOk() || std::memcmp(dec.value().data(), bytes.data(), bytes.size()) != 0) {
        std::cerr << "Structured round-trip mismatch\n";
        return 1;
    }

    std::cout << "LWC double64 SoA: " << bytes.size() << " -> " << comp.value().size()
              << " bytes (" << (static_cast<double>(bytes.size()) / static_cast<double>(comp.value().size()))
              << "x, bit-exact).\n";
    return 0;
}
