// CPU-only checks for driver internals. Does not link Metal or create a GL context.
#include "gl/variant_cache.h"
#include "gl/texture_dependencies.h"
#include "mtl/serials.h"
#include "util/gpu_timing.h"
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static void variants() {
    glsl::VariantKey plain, coarse, coverage;
    coarse.fsr = true;
    coverage.pdc = true;
    mgl::VariantCache<int> cache;
    cache[plain] = 1;
    cache[coarse] = 2;
    cache[coverage] = 3;
    CHECK(cache.size() == 3);
    CHECK(cache.at(coarse) == 2);
    CHECK(cache.at(coverage) == 3);

    auto fetch = plain;
    fetch.attribs[5].enabled = true;
    CHECK(cache.at(fetch) == 1);  // Metal handles classic stage-in formats
    fetch.manualFetch = true;
    cache[fetch] = 4;
    auto other = fetch;
    other.attribs[5].relativeOffset = 16;
    CHECK(!cache.contains(other));

    // Force equal hashes. A match still requires matching shader state.
    struct SameHash {
        size_t operator()(const glsl::VariantKey&) const { return 0; }
    };
    std::unordered_map<glsl::VariantKey, int, SameHash> collided(cache.begin(), cache.end());
    CHECK(collided.size() == cache.size());
    CHECK(!collided.contains(other));
}

static void completionOrder() {
    mgl::CommandSerials serials;
    CHECK(serials.isComplete(0));
    CHECK(!serials.isComplete(1));
    const auto idle = serials.reserve();
    const auto earlier = serials.reserve();
    for (int i = 0; i < 100000; ++i) {
        auto frame = serials.reserve();
        serials.complete(frame);
        CHECK(serials.isComplete(frame));
        CHECK(!serials.isComplete(idle));
        CHECK(!serials.isComplete(earlier));
    }
    CHECK(serials.completedAbove() == 100000);
    CHECK(serials.watermark() == 0);
    serials.complete(idle);
    CHECK(serials.watermark() == idle);
    serials.complete(earlier);
    CHECK(serials.watermark() == serials.next() - 1);
    CHECK(serials.completedAbove() == 0);
    CHECK(!serials.isComplete(serials.next()));
}

static void busyTime() {
    mgl::GpuTiming timing;
    timing.record(12, 13);
    timing.record(4, 7);
    timing.record(2, 6);
    timing.record(3, 4);
    timing.record(0, 10);  // unavailable start timestamp
    timing.record(10, 9);
    CHECK(timing.busySeconds() == 6);
    mgl::PassTiming passes;
    passes.samples = {{12, 13, "draw"}, {4, 7, "blit"}, {3, 4, "blit"}, {2, 6, "draw"}};
    auto totals = passes.totals();
    CHECK(totals.at("draw").first == 5 && totals.at("draw").second == 2);
    CHECK(totals.at("blit").first == 1 && totals.at("blit").second == 2);
}

static void textureHistory() {
    mgl::TextureDependencies deps;
    for (int i = 0; i < 10000; ++i) deps.record(1);
    CHECK(deps.contains(1) && !deps.contains(2));
    for (int i = 1; i <= 100000; ++i) deps.record(i);
    CHECK(deps.all() && deps.contains(1) && deps.contains(200000));
    CHECK(!deps.contains(0));
    deps.clear();
    CHECK(!deps.all() && !deps.contains(1));
}

int main() {
    textureHistory();
    busyTime();
    completionOrder();
    variants();
    std::puts("CPU driver checks passed");
}
