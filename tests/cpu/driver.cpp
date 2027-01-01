// CPU-only checks for driver internals. Does not link Metal or create a GL context.
#include "gl/variant_cache.h"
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

int main() {
    variants();
    std::puts("CPU driver checks passed");
}
