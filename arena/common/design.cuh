// =============================================================================
//  arena/common/design.cuh : resource tracking for Program / Design problems.
//
//  Include order in a problem's cuda/test.cu:   harness.cuh, design.cuh, user_kernel.cu, tests, pz::run_all.
//
//  After the headers it needs are included, the CUDA memory API is replaced by tracking wrappers (macros), so
//  every call in the USER's code is counted: device bytes live/peak, allocations, pinned host bytes,
//  H2D/D2H/D2D bytes and memcpy calls. Tracking is only ON between track_begin() and track_end(), so the
//  harness's own buffers are never counted. Honor system: a determined user can bypass the macros
//  (e.g. ::cuMemAlloc); this is for learning, not a contest. A backup check (cudaMemGetInfo before/after)
//  catches large device allocations that were not seen by the wrappers.
// =============================================================================
#pragma once
#include "harness.cuh"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <mma.h>
#include <chrono>
#include <thread>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace arena {

struct ResState {
    bool active = false;
    long long live = 0, peak = 0, allocs = 0, pinned_live = 0, pinned_peak = 0;
    long long h2d = 0, d2h = 0, d2d = 0, calls = 0, memset_bytes = 0;
    size_t free_before = 0;
    std::map<const void*, long long> dev, host;
    std::vector<std::pair<std::string, double>> vars;
};
inline ResState& R() { static ResState s; return s; }

inline void note_dev(const void* p, size_t n) {
    ResState& s = R();
    if (!s.active || !p) return;
    s.dev[p] = (long long)n; s.live += (long long)n; s.allocs++;
    if (s.live > s.peak) s.peak = s.live;
}
inline void note_host(const void* p, size_t n) {
    ResState& s = R();
    if (!s.active || !p) return;
    s.host[p] = (long long)n; s.pinned_live += (long long)n;
    if (s.pinned_live > s.pinned_peak) s.pinned_peak = s.pinned_live;
}
inline void unnote(std::map<const void*, long long>& m, long long& live, const void* p) {
    auto it = m.find(p);
    if (it != m.end()) { live -= it->second; m.erase(it); }
}

// ---- raw wrappers (void** forms) -------------------------------------------------------------------------
inline cudaError_t arena_w_malloc(void** p, size_t n) { cudaError_t e = ::cudaMalloc(p, n); if (e == cudaSuccess) note_dev(*p, n); return e; }
inline cudaError_t arena_w_malloc_managed(void** p, size_t n, unsigned f) { cudaError_t e = ::cudaMallocManaged(p, n, f); if (e == cudaSuccess) note_dev(*p, n); return e; }
inline cudaError_t arena_w_malloc_async(void** p, size_t n, cudaStream_t s) { cudaError_t e = ::cudaMallocAsync(p, n, s); if (e == cudaSuccess) note_dev(*p, n); return e; }
inline cudaError_t arena_w_malloc_pitch(void** p, size_t* pitch, size_t w, size_t h) {
    cudaError_t e = ::cudaMallocPitch(p, pitch, w, h); if (e == cudaSuccess) note_dev(*p, *pitch * h); return e; }
inline cudaError_t arena_w_malloc_host(void** p, size_t n, unsigned f) { cudaError_t e = ::cudaHostAlloc(p, n, f); if (e == cudaSuccess) note_host(*p, n); return e; }
inline cudaError_t arena_w_free(void* p) { cudaError_t e = ::cudaFree(p); if (e == cudaSuccess) unnote(R().dev, R().live, p); return e; }
inline cudaError_t arena_w_free_async(void* p, cudaStream_t s) { cudaError_t e = ::cudaFreeAsync(p, s); if (e == cudaSuccess) unnote(R().dev, R().live, p); return e; }
inline cudaError_t arena_w_free_host(void* p) { cudaError_t e = ::cudaFreeHost(p); if (e == cudaSuccess) unnote(R().host, R().pinned_live, p); return e; }

inline cudaMemcpyKind classify(const void* dst, const void* src, cudaMemcpyKind k) {
    if (k != cudaMemcpyDefault) return k;
    auto is_dev = [](const void* p) {
        cudaPointerAttributes a;
        if (::cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return false; }
        return a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged;
    };
    bool d = is_dev(dst), s = is_dev(src);
    return d && s ? cudaMemcpyDeviceToDevice : d ? cudaMemcpyHostToDevice : s ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
}
inline void note_copy(const void* dst, const void* src, size_t n, cudaMemcpyKind k) {
    ResState& s = R();
    if (!s.active) return;
    s.calls++;
    k = classify(dst, src, k);
    if (k == cudaMemcpyHostToDevice) s.h2d += (long long)n;
    else if (k == cudaMemcpyDeviceToHost) s.d2h += (long long)n;
    else if (k == cudaMemcpyDeviceToDevice) s.d2d += (long long)n;
}
inline cudaError_t arena_w_memcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) { note_copy(d, s, n, k); return ::cudaMemcpy(d, s, n, k); }
inline cudaError_t arena_w_memcpy_async(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = 0) { note_copy(d, s, n, k); return ::cudaMemcpyAsync(d, s, n, k, st); }
inline cudaError_t arena_w_memcpy2d(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k) { note_copy(d, s, w * h, k); return ::cudaMemcpy2D(d, dp, s, sp, w, h, k); }
inline cudaError_t arena_w_memcpy2d_async(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k, cudaStream_t st = 0) { note_copy(d, s, w * h, k); return ::cudaMemcpy2DAsync(d, dp, s, sp, w, h, k, st); }
inline cudaError_t arena_w_memset(void* p, int v, size_t n) { if (R().active) R().memset_bytes += (long long)n; return ::cudaMemset(p, v, n); }
inline cudaError_t arena_w_memset_async(void* p, int v, size_t n, cudaStream_t st = 0) { if (R().active) R().memset_bytes += (long long)n; return ::cudaMemsetAsync(p, v, n, st); }

// ---- templated T** forms (cudaMalloc & friends are templates in the CUDA headers) --------------------------
template <class T> inline cudaError_t arena_t_malloc(T** p, size_t n) { return arena_w_malloc((void**)p, n); }
template <class T> inline cudaError_t arena_t_malloc_managed(T** p, size_t n, unsigned f = cudaMemAttachGlobal) { return arena_w_malloc_managed((void**)p, n, f); }
template <class T> inline cudaError_t arena_t_malloc_async(T** p, size_t n, cudaStream_t s) { return arena_w_malloc_async((void**)p, n, s); }
template <class T> inline cudaError_t arena_t_malloc_host(T** p, size_t n, unsigned f = 0) { return arena_w_malloc_host((void**)p, n, f); }
template <class T> inline cudaError_t arena_t_host_alloc(T** p, size_t n, unsigned f = cudaHostAllocDefault) { return arena_w_malloc_host((void**)p, n, f); }

// ---- begin / end of a tracked region ---------------------------------------------------------------------
inline void var(const std::string& name, double v) { R().vars.emplace_back(name, v); }

inline void track_begin() {
    ResState& s = R();
    // free anything a previous (failed) test left behind, with the raw API
    for (auto& kv : s.dev) ::cudaFree(const_cast<void*>(kv.first));
    for (auto& kv : s.host) ::cudaFreeHost(const_cast<void*>(kv.first));
    auto keep = s.vars;                       // vars set by the test before the tracked region survive
    s = ResState();
    s.vars = keep;
    cudaDeviceSynchronize();
    size_t tot;
    cudaMemGetInfo(&s.free_before, &tot);
    s.active = true;
}

// The backup check (cudaMemGetInfo before/after) only exists to catch big allocations that bypass the wrappers. The GPU can be shared with a
// desktop session or another judge whose own allocations move the free-memory counter by tens of MB while a test runs (observed: 30-85 MB
// false "leaks"), hence the generous tolerance. Honest leaks are caught exactly by the tracked live bytes, whatever their size.
static const long long kBackupTolerance = 256ll * 1024 * 1024;

// Stop tracking, emit {"type":"resources", ...} for the current test, free leaked blocks (so later tests are clean).
inline void track_end(const std::string& test_name) {
    ResState& s = R();
    cudaDeviceSynchronize();
    s.active = false;
    size_t fr, tot;
    cudaMemGetInfo(&fr, &tot);
    long long delta = (long long)s.free_before - (long long)fr;
    long long leaked = s.live;
    if (leaked <= 0 && delta > kBackupTolerance) {                  // backup check: tolerance for context/module allocations and other GPU users
        // Other processes (a desktop compositor, another judge) can grab and release device memory at any moment: measure again after a
        // pause, and only a drop that persists counts. A real leak of ours is still there.
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        cudaDeviceSynchronize();
        cudaMemGetInfo(&fr, &tot);
        delta = (long long)s.free_before - (long long)fr;
        if (delta > kBackupTolerance) leaked = delta;
    }
    std::string j = "{\"type\":\"resources\",\"test\":" + pz::jstr(test_name) +
        ",\"device_bytes_peak\":" + std::to_string(s.peak) + ",\"allocations\":" + std::to_string(s.allocs) +
        ",\"pinned_host_bytes\":" + std::to_string(s.pinned_peak) + ",\"h2d_bytes\":" + std::to_string(s.h2d) +
        ",\"d2h_bytes\":" + std::to_string(s.d2h) + ",\"d2d_bytes\":" + std::to_string(s.d2d) +
        ",\"memcpy_calls\":" + std::to_string(s.calls) + ",\"memset_bytes\":" + std::to_string(s.memset_bytes) +
        ",\"leaked_bytes\":" + std::to_string(leaked < 0 ? 0 : leaked) + ",\"vars\":{";
    for (size_t i = 0; i < s.vars.size(); ++i)
        { char b[40]; snprintf(b, sizeof b, "%.15g", s.vars[i].second); j += (i ? "," : "") + pz::jstr(s.vars[i].first) + ":" + b; }
    pz::emit(j + "}}");
    for (auto& kv : s.dev) ::cudaFree(const_cast<void*>(kv.first));
    for (auto& kv : s.host) ::cudaFreeHost(const_cast<void*>(kv.first));
    s.dev.clear(); s.host.clear(); s.vars.clear();
}

// ---- host buffers handed to solve(): pageable or pinned (meta "host_memory"); never counted --------------------
template <class T>
struct HostBuf {
    T* p = nullptr; size_t n = 0; bool pinned;
    HostBuf(size_t n_, bool pin) : n(n_), pinned(pin) {
        if (pin) pz::ck(::cudaHostAlloc((void**)&p, std::max<size_t>(n * sizeof(T), 1), cudaHostAllocDefault), "cudaHostAlloc");
        else { p = (T*)malloc(std::max<size_t>(n * sizeof(T), 1)); if (!p) throw pz::Failure("host out of memory", false); }
    }
    HostBuf(const HostBuf&) = delete; HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() { if (p) { if (pinned) ::cudaFreeHost(p); else free(p); } }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};


// Run `f` (which calls the user's code) as the tracked region of the current test, then wait for the GPU.
template <class F> inline void tracked(const std::string& test_name, F f) {
    track_begin();
    try { f(); pz::sync("solve()"); } catch (...) { R().active = false; throw; }
    track_end(test_name);
}

// End-to-end benchmark with a wall clock: the whole call counts, host work and transfers included.
// Emits the same "perf" event as pz::bench. `f` must finish all its work before returning.
// `before` (optional) runs OUTSIDE the timed region before every call (restore an in-place buffer); warmup=false skips
// the untimed first call (for very slow solutions).
template <class F> inline void bench_wall(const std::string& name, double bytes, double flops, F f, int iters = 7,
                                          const std::function<void()>& before = nullptr, bool warmup = true) {
    if (!pz::opts().perf || !pz::cur() || !pz::cur()->passed) return;
    if (warmup) { if (before) before(); f(); pz::sync("benchmark warmup"); }
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        if (before) before();
        auto a = std::chrono::steady_clock::now();
        f(); cudaDeviceSynchronize();
        auto b = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    pz::sync("benchmark");
    std::sort(ts.begin(), ts.end());
    double ms = ts[ts.size() / 2];
    std::string j = "{\"type\":\"perf\",\"name\":" + pz::jstr(name) + ",\"ms\":" + pz::jnum(ms) + ",\"min_ms\":" + pz::jnum(ts[0]);
    if (bytes > 0) j += ",\"gbps\":" + pz::jnum(bytes / (ms * 1e-3) / 1e9);
    if (flops > 0) j += ",\"gflops\":" + pz::jnum(flops / (ms * 1e-3) / 1e9);
    pz::emit(j + "}");
}

}  // namespace arena

// global-scope names, so that ::cudaMalloc(...) written by the user still parses
using ::arena::arena_t_host_alloc;
using ::arena::arena_t_malloc;
using ::arena::arena_t_malloc_async;
using ::arena::arena_t_malloc_host;
using ::arena::arena_t_malloc_managed;
using ::arena::arena_w_free;
using ::arena::arena_w_free_async;
using ::arena::arena_w_free_host;
using ::arena::arena_w_malloc;
using ::arena::arena_w_malloc_async;
using ::arena::arena_w_malloc_host;
using ::arena::arena_w_malloc_managed;
using ::arena::arena_w_malloc_pitch;
using ::arena::arena_w_memcpy;
using ::arena::arena_w_memcpy2d;
using ::arena::arena_w_memcpy2d_async;
using ::arena::arena_w_memcpy_async;
using ::arena::arena_w_memset;
using ::arena::arena_w_memset_async;

// ---- the macros: only the USER's code (included after this header) sees them ---------------------------------
#define cudaMalloc(...)         arena_t_malloc(__VA_ARGS__)
#define cudaMallocManaged(...)  arena_t_malloc_managed(__VA_ARGS__)
#define cudaMallocAsync(...)    arena_t_malloc_async(__VA_ARGS__)
#define cudaMallocHost(...)     arena_t_malloc_host(__VA_ARGS__)
#define cudaHostAlloc(...)      arena_t_host_alloc(__VA_ARGS__)
#define cudaMallocPitch(...)    arena_w_malloc_pitch(__VA_ARGS__)
#define cudaFree(...)           arena_w_free(__VA_ARGS__)
#define cudaFreeAsync(...)      arena_w_free_async(__VA_ARGS__)
#define cudaFreeHost(...)       arena_w_free_host(__VA_ARGS__)
#define cudaMemcpy(...)         arena_w_memcpy(__VA_ARGS__)
#define cudaMemcpyAsync(...)    arena_w_memcpy_async(__VA_ARGS__)
#define cudaMemcpy2D(...)       arena_w_memcpy2d(__VA_ARGS__)
#define cudaMemcpy2DAsync(...)  arena_w_memcpy2d_async(__VA_ARGS__)
#define cudaMemset(...)         arena_w_memset(__VA_ARGS__)
#define cudaMemsetAsync(...)    arena_w_memset_async(__VA_ARGS__)
