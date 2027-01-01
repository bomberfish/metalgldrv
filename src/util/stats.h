#pragma once
#include <atomic>
#include <cstdint>
// Lightweight counters for diagnosing driver behavior in the field (METALGLDRV_STATS=1).
namespace mgl {
extern std::atomic<bool> g_statsEnabled;
void setStatsEnabled(bool enabled);
// A window swap, a drawable submission and an actual presentation are different
// events in mailbox mode. Metal reports a zero presentation time for skipped frames.
void statWindowSwap(bool mailbox, bool vsync);
// A completion from an earlier period of live statistics must not be
// charged to the next period. Zero disables recording.
uint64_t statsSession();
void statPresentation(uint64_t session, bool shown);
void statGpuInterval(uint64_t session, double start, double end, int tessStage = -1);
// Counts an event attributed to the calling function (resolved with dladdr).
void statCaller(const char* event, void* returnAddress);
void statCount(const char* event);
// Adds `amount` to a counter attributed to the caller.
void statAddCaller(const char* event, void* returnAddress, uint64_t amount);
// Logs and resets the counters at most every 5 seconds.
void statMaybeReport();
// Re-reads METALGLDRV_STATS and METALGLDRV_TRACE_CALLS (after the environment changed, e.g. from the conf file).
void statsRefreshFromEnv();
// METALGLDRV_HITCH_MS=<n>: called once per presented frame; when the frame took more than n ms, logs the time
// spent in GL calls since the previous frame, per thread and entry point.
extern std::atomic<int> g_hitchMs;
void setHitchThreshold(int ms);
void hitchFrameEnd();
// Shader work done on GL threads, reported with hitches: what (variant compile, pipeline creation...), how long.
void hitchCompile(const char* what, double ms);
// METALGLDRV_PROFILE_PASSES=1 (debugging; changes performance): every render pass is committed in its own
// command buffer, tagged with a label, and the stats report lists GPU time per label.
extern bool g_profilePasses;
inline bool profilePassesEnabled() { return g_profilePasses && g_statsEnabled.load(std::memory_order_relaxed); }
void profileTag(uint64_t serial, const char* label);
void profileComplete(uint64_t serial, double gpuSeconds);
void profileAdd(const char* label, double gpuSeconds);  // time not tied to a serial (tessellation pre-passes)
}  // namespace mgl
#define MGL_STAT_CALLER(ev) do { if (::mgl::g_statsEnabled) ::mgl::statCaller(ev, __builtin_return_address(0)); } while (0)
#define MGL_STAT(ev) do { if (::mgl::g_statsEnabled) ::mgl::statCount(ev); } while (0)
