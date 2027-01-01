#pragma once
#include <atomic>
#include "util/log.h"

namespace mgl::live {
// The Fabric screen publishes overrides without modifying the process environment
// underneath other threads. Until the first edit, use the normal driver settings.
struct Flag {
    const char* name;
    bool fallback;
    std::atomic<int> value{-1};

    bool enabled(bool cached = true) const {
        int v = value.load(std::memory_order_relaxed);
        if (v >= 0) return v != 0;
        return cached ? envFlagCached(name, fallback) : envFlag(name, fallback);
    }
};
inline Flag metalFX{"METALGLDRV_USE_METALFX", false};
inline Flag implicitPatches{"METALGLDRV_IMPLICIT_PATCHES", false};
inline Flag lazyCompile{"METALGLDRV_LAZY_COMPILE", false};
inline Flag optimizedTextures{"METALGLDRV_GPU_OPTIMIZED_TEXTURES", false};
inline Flag skipUnusedFS{"METALGLDRV_SKIP_UNUSED_FS", true};
inline Flag tessMetal{"METALGLDRV_TESS_METAL", true};
inline Flag tessFast{"METALGLDRV_TESS_FAST", true};
inline Flag tessBatch{"METALGLDRV_TESS_BATCH", true};
inline Flag tessMetalTrack{"METALGLDRV_TESS_MTL_TRACK", true};
inline Flag tessPrepTrack{"METALGLDRV_TESS_PREP_TRACK", true};
inline Flag tessSegment{"METALGLDRV_TESS_SEGMENT_DRAWS", true};
inline Flag tessCompute{"METALGLDRV_TESS_PASS1", false};
inline Flag* flags[] = {&metalFX, &implicitPatches, &lazyCompile, &optimizedTextures, &skipUnusedFS,
                        &tessMetal, &tessFast, &tessBatch, &tessMetalTrack, &tessPrepTrack, &tessSegment, &tessCompute};
inline std::atomic<int> maxFPS{-1};
enum Presentation { Startup = -1, FIFO, Mailbox, Immediate, VSync };
inline std::atomic<int> presentation{Startup};
}  // namespace mgl::live
