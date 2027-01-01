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

    bool enabled() const {
        int v = value.load(std::memory_order_relaxed);
        return v < 0 ? envFlagCached(name, fallback) : v != 0;
    }
};
inline Flag metalFX{"METALGLDRV_USE_METALFX", false};
inline Flag implicitPatches{"METALGLDRV_IMPLICIT_PATCHES", false};
inline Flag lazyCompile{"METALGLDRV_LAZY_COMPILE", false};
inline Flag optimizedTextures{"METALGLDRV_GPU_OPTIMIZED_TEXTURES", false};
inline Flag skipUnusedFS{"METALGLDRV_SKIP_UNUSED_FS", true};
inline std::atomic<int> maxFPS{-1};
enum Presentation { Startup = -1, FIFO, Mailbox, Immediate, VSync };
inline std::atomic<int> presentation{Startup};
}  // namespace mgl::live
