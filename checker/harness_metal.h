// =============================================================================
//  GPU Dojo — Metal test harness (Objective-C++)
//
//  A puzzle's test.mm includes this header, registers test cases and calls
//  pz::run_all(argc, argv).  The learner's .metal source is NOT compiled here:
//  the harness reads it at run time and asks Metal to build it with
//  -[MTLDevice newLibraryWithSource:options:error:].  That only needs the
//  Xcode command line tools (clang++ and the Metal framework), not full Xcode.
//
//  Events use the same "@@PZ {json}" lines as harness.cuh / harness_triton.py:
//    device, plan, test, perf, fatal, compile_error, done.
//
//  Run:  ./test_binary --user path/to/your_code.metal [--only NAME] [--no-perf]
//                       [--sanitize] [--examples] [--stop-on-fail]
//
//  MTL_DEBUG_LAYER=1 and MTL_SHADER_VALIDATION=1 make Metal print API and
//  shader validation diagnostics; the Python runner uses them for an optional
//  second run.  There is no race checker in Metal.
// =============================================================================
#pragma once

#if !defined(__APPLE__)
#error "harness_metal.h requires macOS (Metal)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace pz {

// ----------------------------------------------------------------------------
// Options
// ----------------------------------------------------------------------------
struct Options {
    std::string user;            // learner's .metal file
    std::string only;
    bool perf = true;
    bool sanitize = false;       // exact buffers, no guards, no heavy tests
    bool examples_only = false;
    bool stop_on_fail = false;
    std::vector<std::string> flags;
};
inline Options& opts() { static Options o; return o; }
inline bool has_flag(const std::string& f) {
    for (auto& x : opts().flags) if (x == f) return true;
    return false;
}

// ----------------------------------------------------------------------------
// JSON helpers and events
// ----------------------------------------------------------------------------
inline std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o + "\"";
}

inline double to_d(float v) { return (double)v; }
inline double to_d(double v) { return v; }
template <class T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
inline double to_d(T v) { return (double)v; }

template <class T>
inline std::string jnum(T v) {
    if (std::is_integral<T>::value) return std::to_string((long long)to_d(v));
    double d = to_d(v);
    if (std::isnan(d)) return "\"nan\"";
    if (std::isinf(d)) return d > 0 ? "\"inf\"" : "\"-inf\"";
    char b[40];
    snprintf(b, sizeof b, "%.7g", d);
    return b;
}

inline std::string fmt_num(double d) {
    if (std::isnan(d)) return "nan";
    if (std::isinf(d)) return d > 0 ? "inf" : "-inf";
    char b[40];
    snprintf(b, sizeof b, "%.6g", d);
    return b;
}

inline void emit(const std::string& json) {
    fflush(stdout);
    printf("\n@@PZ %s\n", json.c_str());
    fflush(stdout);
}

// ----------------------------------------------------------------------------
// Errors
// ----------------------------------------------------------------------------
struct Failure : std::runtime_error {
    bool fatal;
    Failure(const std::string& m, bool f = false) : std::runtime_error(m), fatal(f) {}
};
struct CompileFailure : std::runtime_error {
    explicit CompileFailure(const std::string& m) : std::runtime_error(m) {}
};

// ----------------------------------------------------------------------------
// Metal device, queue, user library and pipeline cache
// ----------------------------------------------------------------------------
inline id<MTLDevice> device() {
    static id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    return d;
}
inline id<MTLCommandQueue> queue() {
    static id<MTLCommandQueue> q = [device() newCommandQueue];
    return q;
}

// Parse the Metal compiler's "program_source:L:C: error: ..." lines.
inline void parse_compile_error(const std::string& raw, std::string& clean, std::string& diagnostics_json) {
    clean = raw;
    std::string fixed;
    fixed.reserve(raw.size());
    std::regex re("(?:program_source|your_code\\.metal):([0-9]+):([0-9]+):[ ]*(error|warning):[ ]*([^\\n]*)");
    std::string rest = raw;
    std::string diags = "[";
    bool first = true;
    std::smatch m;
    while (std::regex_search(rest, m, re)) {
        fixed += m.prefix().str();
        fixed += "your_code.metal:" + m[1].str() + ":" + m[2].str() + ": " + m[3].str() + ": " + m[4].str();
        if (!first) diags += ",";
        first = false;
        diags += "{\"line\":" + m[1].str() + ",\"col\":" + m[2].str() +
                 ",\"severity\":" + jstr(m[3].str()) + ",\"message\":" + jstr(m[4].str()) + "}";
        rest = m.suffix().str();
    }
    fixed += rest;
    clean = fixed;
    diags += "]";
    diagnostics_json = diags;
}

inline id<MTLLibrary>& user_library_slot() { static id<MTLLibrary> lib = nil; return lib; }

inline bool ensure_user_library() {
    static bool tried = false;
    static bool ok = false;
    if (tried) return ok;
    tried = true;
    if (opts().user.empty()) {
        emit("{\"type\":\"compile_error\",\"kind\":\"metal\",\"log\":\"No --user .metal file was passed to the harness.\",\"diagnostics\":[]}");
        return ok = false;
    }
    NSError* err = nil;
    NSString* path = [NSString stringWithUTF8String:opts().user.c_str()];
    NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "could not read the .metal file";
        emit("{\"type\":\"compile_error\",\"kind\":\"metal\",\"log\":" + jstr(msg) + ",\"diagnostics\":[]}");
        return ok = false;
    }
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.fastMathEnabled = NO;
    user_library_slot() = [device() newLibraryWithSource:src options:o error:&err];
    if (!user_library_slot()) {
        std::string raw = err ? [[err localizedDescription] UTF8String] : "Metal could not compile the source.";
        std::string clean, diags;
        parse_compile_error(raw, clean, diags);
        emit("{\"type\":\"compile_error\",\"kind\":\"metal\",\"log\":" + jstr(clean) + ",\"diagnostics\":" + diags + "}");
        return ok = false;
    }
    return ok = true;
}

inline id<MTLComputePipelineState> pipeline(const std::string& name) {
    static NSMutableDictionary* cache = nil;
    if (!cache) cache = [NSMutableDictionary dictionary];
    NSString* ns = [NSString stringWithUTF8String:name.c_str()];
    id<MTLComputePipelineState> cached = [cache objectForKey:ns];
    if (cached) return cached;
    if (!ensure_user_library()) throw CompileFailure("the Metal source did not compile");
    NSError* err = nil;
    id<MTLLibrary> lib = user_library_slot();
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) {
        throw CompileFailure("the kernel `" + name + "` was not found in your .metal file. "
                             "A Metal compute kernel starts with `kernel void " + name + "(...)`.");
    }
    id<MTLComputePipelineState> pso = [device() newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "Metal could not build the pipeline";
        throw CompileFailure(msg);
    }
    [cache setObject:pso forKey:ns];
    return pso;
}

// ----------------------------------------------------------------------------
// Buffer with guard zones (shared storage; CPU and GPU see the same bytes)
// ----------------------------------------------------------------------------
template <class T>
class MBuf {
    id<MTLBuffer> buf_ = nil;
    NSUInteger n_ = 0, g_ = 0;

    void alloc(size_t n) {
        n_ = (NSUInteger)n;
        g_ = opts().sanitize ? 0 : 1024;
        size_t elems = n_ + 2 * g_;
        if (elems == 0) elems = 1;
        buf_ = [device() newBufferWithLength:elems * sizeof(T) options:MTLResourceStorageModeShared];
        if (!buf_) throw Failure("Metal could not allocate a buffer", true);
        memset([buf_ contents], 0xA5, elems * sizeof(T));
    }

public:
    explicit MBuf(size_t n) { alloc(n); }
    MBuf(size_t n, T init) { alloc(n); std::vector<T> h(n, init); upload(h); }
    explicit MBuf(const std::vector<T>& h) { alloc(h.size()); upload(h); }
    MBuf(const MBuf&) = delete;
    MBuf& operator=(const MBuf&) = delete;

    id<MTLBuffer> buffer() const { return buf_; }
    NSUInteger offset() const { return g_ * sizeof(T); }
    T* ptr() const { return (T*)[buf_ contents] + g_; }
    size_t size() const { return n_; }

    void fill_bytes(unsigned char v) { if (n_) memset(ptr(), v, n_ * sizeof(T)); }
    void upload(const std::vector<T>& h) {
        if (h.size() != (size_t)n_) throw Failure("internal: upload size mismatch");
        if (n_) memcpy(ptr(), h.data(), n_ * sizeof(T));
    }
    std::vector<T> host() const {
        std::vector<T> h(n_);
        if (n_) memcpy(h.data(), ptr(), n_ * sizeof(T));
        return h;
    }
    size_t guard_damage(std::string* where, long long* elem_offset) const {
        if (g_ == 0) return 0;
        const unsigned char* base = (const unsigned char*)[buf_ contents];
        size_t gb = g_ * sizeof(T);
        size_t bad = 0;
        long long first_hi = -1, last_lo = -1;
        for (size_t i = 0; i < gb; ++i) {
            if (base[i] != 0xA5) { ++bad; last_lo = (long long)i; }
            if (base[gb + n_ * sizeof(T) + i] != 0xA5) { ++bad; if (first_hi < 0) first_hi = (long long)i; }
        }
        if (bad) {
            if (first_hi >= 0) { *where = "after the end"; *elem_offset = first_hi / (long long)sizeof(T) + 1; }
            else { *where = "before the start"; *elem_offset = (long long)(g_ - last_lo / sizeof(T)); }
        }
        return bad;
    }
};

// ----------------------------------------------------------------------------
// Test registry and the current test record
// ----------------------------------------------------------------------------
struct TestCase {
    std::string name;
    int points;
    bool heavy;
    bool example;
    std::function<void()> fn;
};
inline std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }

inline void add_test(const std::string& name, int points, std::function<void()> fn, bool heavy = false,
                     bool example = false) {
    registry().push_back({name, points, heavy, example, std::move(fn)});
}

struct Current {
    bool passed = true;
    std::vector<std::string> checks, shows, info, params;
};
inline Current*& cur() { static Current* c = nullptr; return c; }

inline void record_check(const std::string& label, bool ok, const std::string& msg,
                         const std::string& extra = "") {
    if (!ok && cur()) cur()->passed = false;
    if (!cur()) return;
    std::string j = "{\"label\":" + jstr(label) + ",\"passed\":" + (ok ? "true" : "false") +
                    ",\"message\":" + jstr(msg);
    if (!extra.empty()) j += "," + extra;
    cur()->checks.push_back(j + "}");
}
inline void info(const std::string& key, const std::string& value) {
    if (cur()) cur()->info.push_back("[" + jstr(key) + "," + jstr(value) + "]");
}
inline void param(const std::string& key, const std::string& value) {
    if (cur()) cur()->params.push_back("[" + jstr(key) + "," + jstr(value) + "]");
}
inline void expect_true(const std::string& label, bool cond, const std::string& msg) {
    record_check(label, cond, msg);
}

// ----------------------------------------------------------------------------
// Small JSON windows for show/expect_close
// ----------------------------------------------------------------------------
template <class T>
inline std::string window_json(const std::vector<T>& v, int rows, int cols, int r0, int c0, int wr, int wc) {
    std::string j = "[";
    for (int r = r0; r < std::min(rows, r0 + wr); ++r) {
        if (r > r0) j += ",";
        j += "[";
        for (int c = c0; c < std::min(cols, c0 + wc); ++c) {
            if (c > c0) j += ",";
            size_t idx = (size_t)r * cols + c;
            j += idx < v.size() ? jnum(v[idx]) : "null";
        }
        j += "]";
    }
    return j + "]";
}
inline void window_origin(int rows, int cols, long long bad, int* r0, int* c0, int* wr, int* wc) {
    if (rows == 1) { *wr = 1; *wc = 64; } else { *wr = 16; *wc = 16; }
    *r0 = 0; *c0 = 0;
    if (bad >= 0) {
        int br = (int)(bad / cols), bc = (int)(bad % cols);
        if (br >= *wr) *r0 = std::max(0, br - *wr / 2);
        if (bc >= *wc) *c0 = std::max(0, bc - *wc / 2);
    }
}
inline std::string idx_str(long long i, int rows, int cols) {
    if (rows == 1) return "[" + std::to_string(i) + "]";
    return "[" + std::to_string(i / cols) + "][" + std::to_string(i % cols) + "]";
}

template <class T>
inline void show(const std::string& label, const std::vector<T>& v, int rows = 1, int cols = -1) {
    if (!cur()) return;
    if (cols < 0) cols = (int)v.size() / std::max(rows, 1);
    int r0, c0, wr, wc;
    window_origin(rows, cols, -1, &r0, &c0, &wr, &wc);
    cur()->shows.push_back("{\"label\":" + jstr(label) + ",\"shape\":[" + std::to_string(rows) + "," +
                           std::to_string(cols) + "],\"len\":" + std::to_string(v.size()) + ",\"data\":" +
                           window_json(v, rows, cols, 0, 0, wr, wc) + "}");
}

template <class T>
inline bool expect_close(const std::string& label, const std::vector<T>& got, const std::vector<T>& exp,
                         int rows = 1, int cols = -1, double atol = 1e-5, double rtol = 1e-5) {
    if (cols < 0) cols = (int)exp.size() / std::max(rows, 1);
    if (got.size() != exp.size()) { record_check(label, false, "internal: size mismatch"); return false; }
    long long nbad = 0, first = -1;
    double max_err = 0;
    std::string bads = "[";
    int nb = 0;
    for (size_t i = 0; i < exp.size(); ++i) {
        double g = to_d(got[i]), e = to_d(exp[i]);
        bool ok;
        if (std::isnan(e)) ok = std::isnan(g);
        else if (std::isnan(g) || std::isinf(g)) ok = (g == e);
        else ok = std::fabs(g - e) <= atol + rtol * std::fabs(e);
        if (!ok) {
            if (first < 0) first = (long long)i;
            ++nbad;
            max_err = std::max(max_err, std::isfinite(g) ? std::fabs(g - e) : INFINITY);
            if (nb < 10) {
                if (nb) bads += ",";
                bads += "{\"idx\":" + jstr(idx_str((long long)i, rows, cols)) + ",\"flat\":" + std::to_string(i) +
                        ",\"exp\":" + jnum(exp[i]) + ",\"got\":" + jnum(got[i]) + "}";
                ++nb;
            }
        }
    }
    bads += "]";
    int r0, c0, wr, wc;
    window_origin(rows, cols, first, &r0, &c0, &wr, &wc);
    std::string extra = "\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) + "],\"origin\":[" +
                        std::to_string(r0) + "," + std::to_string(c0) + "],\"expected\":" +
                        window_json(exp, rows, cols, r0, c0, wr, wc) + ",\"actual\":" +
                        window_json(got, rows, cols, r0, c0, wr, wc) + ",\"bad\":" + bads +
                        ",\"n_bad\":" + std::to_string(nbad) + ",\"n\":" + std::to_string(exp.size());
    std::string msg;
    if (nbad == 0) msg = "all " + std::to_string(exp.size()) + " values match";
    else msg = std::to_string(nbad) + " of " + std::to_string(exp.size()) + " values are wrong (max error " +
               fmt_num(max_err) + "). First: " + label + idx_str(first, rows, cols) + " expected " +
               fmt_num(to_d(exp[first])) + " but got " + fmt_num(to_d(got[first]));
    record_check(label, nbad == 0, msg, extra);
    return nbad == 0;
}

template <class T>
inline bool expect_equal(const std::string& label, const std::vector<T>& got, const std::vector<T>& exp,
                         int rows = 1, int cols = -1) {
    return expect_close(label, got, exp, rows, cols, 0.0, 0.0);
}

template <class T>
inline bool check_guards(const MBuf<T>& buf, const std::string& label) {
    if (opts().sanitize) return true;
    std::string where;
    long long off = 0;
    size_t bad = buf.guard_damage(&where, &off);
    if (bad) {
        record_check(label + " bounds", false,
                     "Out-of-bounds write! Something wrote " + where + " of `" + label + "` (about " +
                         std::to_string(off) + " element(s) " + (where[0] == 'a' ? "past the end" : "before it") +
                         "). Guard your index with a bounds check.",
                     "\"kind\":\"memory\"");
        return false;
    }
    record_check(label + " bounds", true, "no out-of-bounds writes detected", "\"kind\":\"memory\"");
    return true;
}

template <class T>
inline bool check_input_unchanged(const MBuf<T>& buf, const std::vector<T>& original, const std::string& label) {
    std::vector<T> now = buf.host();
    bool same = now.size() == original.size() &&
                (now.empty() || memcmp(now.data(), original.data(), now.size() * sizeof(T)) == 0);
    record_check(label + " unchanged", same,
                 same ? "the input was not modified" : "The input `" + label + "` was modified. A kernel must write only to its output.");
    return same;
}

// ----------------------------------------------------------------------------
// Dispatch and timing
// ----------------------------------------------------------------------------
inline double& last_gpu_ms() { static double v = 0.0; return v; }

template <class T>
inline void bind_buffer(id<MTLComputeCommandEncoder> enc, NSUInteger index, MBuf<T>& b) {
    [enc setBuffer:b.buffer() offset:b.offset() atIndex:index];
}

inline void check_command_buffer(id<MTLCommandBuffer> cb, const char* what) {
    if (cb.status == MTLCommandBufferStatusError) {
        std::string msg = cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown Metal error";
        throw Failure(std::string("Metal error after ") + what + ": " + msg, true);
    }
}

template <typename... Bs>
inline id<MTLCommandBuffer> launch_impl(id<MTLComputePipelineState> pso, MTLSize grid, MTLSize tg,
                                        Bs&... bufs) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        NSUInteger index = 0;
        (void)std::initializer_list<int>{((void)bind_buffer(enc, index++, bufs), 0)...};
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        NSTimeInterval t0 = [NSDate timeIntervalSinceReferenceDate];
        [cb commit];
        [cb waitUntilCompleted];
        NSTimeInterval t1 = [NSDate timeIntervalSinceReferenceDate];
        check_command_buffer(cb, "kernel launch");
        double ms;
        if (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime)
            ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        else
            ms = (t1 - t0) * 1000.0;
        last_gpu_ms() = ms;
        return cb;
    }
}

// One thread per element (or per grid position), with non-uniform threadgroups.
template <typename... Bs>
inline id<MTLCommandBuffer> launch(id<MTLComputePipelineState> pso, NSUInteger total, Bs&... bufs) {
    NSUInteger tw = pso.maxTotalThreadsPerThreadgroup;
    if (tw > 64) tw = 64;
    if (tw == 0) tw = 1;
    return launch_impl(pso, MTLSizeMake(total, 1, 1), MTLSizeMake(tw, 1, 1), bufs...);
}

// Explicit threadgroup count (for puzzles that dispatch whole threadgroups).
template <typename... Bs>
inline id<MTLCommandBuffer> launch_threadgroups(id<MTLComputePipelineState> pso, MTLSize groups, MTLSize tg,
                                                Bs&... bufs) {
    id<MTLCommandBuffer> cb = [queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    NSUInteger index = 0;
    (void)std::initializer_list<int>{((void)bind_buffer(enc, index++, bufs), 0)...};
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    [enc endEncoding];
    NSTimeInterval t0 = [NSDate timeIntervalSinceReferenceDate];
    [cb commit];
    [cb waitUntilCompleted];
    NSTimeInterval t1 = [NSDate timeIntervalSinceReferenceDate];
    check_command_buffer(cb, "kernel launch");
    double ms = (cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime)
                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : (t1 - t0) * 1000.0;
    last_gpu_ms() = ms;
    return cb;
}

inline void sync(const char* = "kernel launch") { /* launch() waits; kept for harness parity */ }

// ----------------------------------------------------------------------------
// Benchmark: warm-up, then the median of GPUStartTime/GPUEndTime deltas
// ----------------------------------------------------------------------------
inline void bench(const std::string& name, double bytes, double flops, const std::function<void()>& launch,
                  int iters = 15, const std::function<void()>& before = nullptr) {
    if (!opts().perf || !cur() || !cur()->passed) return;
    for (int i = 0; i < 3; ++i) { if (before) before(); launch(); }
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        if (before) { before(); }
        launch();
        ts.push_back(last_gpu_ms());
    }
    std::sort(ts.begin(), ts.end());
    double ms = ts.empty() ? 0.0 : ts[ts.size() / 2];
    if (ms <= 0) return;
    std::string j = "{\"type\":\"perf\",\"name\":" + jstr(name) + ",\"ms\":" + jnum(ms) +
                    ",\"min_ms\":" + jnum(ts.front()) + ",\"max_ms\":" + jnum(ts.back());
    if (bytes > 0) j += ",\"gbps\":" + jnum(bytes / (ms * 1e-3) / 1e9);
    if (flops > 0) j += ",\"gflops\":" + jnum(flops / (ms * 1e-3) / 1e9);
    emit(j + "}");
}

// ----------------------------------------------------------------------------
// Data helpers
// ----------------------------------------------------------------------------
template <class T = float>
inline std::vector<T> arange(size_t n, double start = 0) {
    std::vector<T> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (T)(start + (double)i);
    return v;
}
inline std::vector<float> rand_floats(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}
inline std::vector<float> rand_ints(size_t n, int lo, int hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = (float)d(g);
    return v;
}

// ----------------------------------------------------------------------------
// Main driver
// ----------------------------------------------------------------------------
inline int run_all(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--user" && i + 1 < argc) opts().user = argv[++i];
        else if (a == "--only" && i + 1 < argc) opts().only = argv[++i];
        else if (a == "--no-perf") opts().perf = false;
        else if (a == "--sanitize") { opts().sanitize = true; opts().perf = false; }
        else if (a == "--examples") opts().examples_only = true;
        else if (a == "--stop-on-fail") opts().stop_on_fail = true;
        else opts().flags.push_back(a);
    }

    @autoreleasepool {
        if (!device()) {
            emit("{\"type\":\"fatal\",\"message\":\"No Metal device available. Run this on an Apple Silicon Mac.\"}");
            return 3;
        }
        MTLSize max_tg = device().maxThreadsPerThreadgroup;
        emit("{\"type\":\"device\",\"name\":" + jstr([device().name UTF8String]) +
             ",\"cc\":\"metal\",\"unified_memory\":" + (device().hasUnifiedMemory ? "true" : "false") +
             ",\"max_threads_per_threadgroup\":" + std::to_string(max_tg.width) + "}");

        if (!ensure_user_library()) return 2;

        std::string plan = "{\"type\":\"plan\",\"tests\":[";
        bool firstp = true;
        for (auto& t : registry()) {
            if (!opts().only.empty() && t.name != opts().only) continue;
            if (opts().examples_only && !t.example) continue;
            if (!firstp) plan += ",";
            firstp = false;
            plan += "{\"name\":" + jstr(t.name) + ",\"points\":" + std::to_string(t.points) +
                    ",\"heavy\":" + (t.heavy ? "true" : "false") +
                    ",\"example\":" + (t.example ? "true" : "false") + "}";
        }
        emit(plan + "]}");

        for (auto& t : registry()) {
            if (!opts().only.empty() && t.name != opts().only) continue;
            if (opts().examples_only && !t.example) continue;
            if (opts().sanitize && t.heavy) {
                emit("{\"type\":\"test\",\"name\":" + jstr(t.name) + ",\"skipped\":true}");
                continue;
            }
            Current c;
            cur() = &c;
            bool fatal = false;
            std::string fatal_msg;
            try {
                t.fn();
            } catch (const CompileFailure& e) {
                cur() = nullptr;
                std::string msg = e.what();
                emit("{\"type\":\"compile_error\",\"kind\":\"metal\",\"log\":" + jstr(msg) + ",\"diagnostics\":[]}");
                return 2;
            } catch (const Failure& f) {
                record_check("runtime", false, f.what());
                fatal = f.fatal;
                fatal_msg = f.what();
            } catch (const std::exception& e) {
                record_check("runtime", false, std::string("exception: ") + e.what());
            }
            // A test must record at least one check. A future benchmark-only test
            // must still call expect_true/check_guards (this is deliberate).
            if (c.checks.empty()) record_check("result", false, "internal: test recorded no checks");
            std::string j = "{\"type\":\"test\",\"name\":" + jstr(t.name) + ",\"points\":" +
                            std::to_string(t.points) + ",\"passed\":" + (c.passed ? "true" : "false") +
                            ",\"checks\":[";
            for (size_t i = 0; i < c.checks.size(); ++i) j += (i ? "," : "") + c.checks[i];
            j += "],\"shows\":[";
            for (size_t i = 0; i < c.shows.size(); ++i) j += (i ? "," : "") + c.shows[i];
            j += "],\"info\":[";
            for (size_t i = 0; i < c.info.size(); ++i) j += (i ? "," : "") + c.info[i];
            j += "],\"params\":[";
            for (size_t i = 0; i < c.params.size(); ++i) j += (i ? "," : "") + c.params[i];
            j += "],\"heavy\":" + std::string(t.heavy ? "true" : "false") +
                 ",\"example\":" + (t.example ? "true" : "false") + "}";
            emit(j);
            cur() = nullptr;
            if (fatal) {
                emit("{\"type\":\"fatal\",\"message\":" + jstr(fatal_msg) + "}");
                return 1;
            }
            if (opts().stop_on_fail && !c.passed) {
                emit("{\"type\":\"stopped\"}");
                return 1;
            }
        }
        emit("{\"type\":\"done\"}");
        return 0;
    }
}

}  // namespace pz
