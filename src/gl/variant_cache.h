#pragma once
#include <unordered_map>
#include "glsl/glsl.h"

namespace mgl {

// Hash only initialized fields. The cache also checks VariantKey equality:
// shader identity must never depend on the hash being collision-free.
struct VariantHash {
    size_t operator()(const glsl::VariantKey& k) const {
        uint64_t h = uint64_t(k.kind) | uint64_t(k.primitive) << 8 | uint64_t(k.advancedBlend) << 16 |
                     uint64_t(k.patchVertices) << 24 | uint64_t(k.attribSignFlip) << 32;
        auto mix = [&](uint64_t x) { h = (h ^ x) * 0x100000001b3ull ^ (h >> 29); };
        mix(k.flatshadeLastVertex | k.rasterDiscard << 1 | k.manualFetch << 2 | k.xfbInVertex << 3 |
            k.sampleShading << 4 | k.sampleMask << 5 | k.source1FromLocation1 << 6 | k.fsr << 7 |
            k.pdc << 8 | k.softwareReduction << 9 | k.tessComputePass << 10 | k.tessMetal << 11 |
            k.depthBounds << 12 | k.tessFused << 20);
        if (k.sparseImageSlots || k.msArraySlots) {
            mix(k.sparseImageSlots);
            mix(k.msArraySlots);
            mix(k.msArray4);
        }
        if (k.usesVertexFetch()) {
            for (size_t i = 0; i < std::size(k.attribs); ++i) {
                const auto& f = k.attribs[i];
                if (!f.enabled) continue;
                mix(i | uint64_t(f.normalized) << 5 | uint64_t(f.integer) << 6 | uint64_t(f.isDouble) << 7 |
                    uint64_t(f.size) << 8 | uint64_t(f.binding) << 16 | uint64_t(f.glType) << 32);
                mix(f.relativeOffset);
            }
        }
        return h;
    }
};

template<class T>
using VariantCache = std::unordered_map<glsl::VariantKey, T, VariantHash>;

}  // namespace mgl
