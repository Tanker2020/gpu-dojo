// =============================================================================
//  CUDA Puzzles — test harness
//
//  Every puzzle's test.cu includes this header, then the user's kernel file,
//  then registers test cases and calls pz::run_all().
//
//  The harness talks to the Python runner through stdout lines that start with
//  "@@PZ " followed by a JSON object. Everything else on stdout (e.g. printf
//  from your kernels) is shown to you as program output.
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace pz {

// ----------------------------------------------------------------------------
// Options (set from argv in run_all)
// ----------------------------------------------------------------------------
struct Options {
    bool sanitize = false;  // running under compute-sanitizer: no guards, no perf, skip heavy tests
    bool perf = true;       // run benchmarks
    std::string only;       // run only the test with this name
    bool examples_only = false;  // arena: run only tests registered with example=true
    bool stop_on_fail = false;   // arena: stop after the first failing test (emits {"type":"stopped"})
    std::vector<std::string> flags;  // any other --flag (e.g. --selftest, --cross-oracle)
};
inline Options& opts() { static Options o; return o; }
inline bool has_flag(const std::string& f) {
    for (auto& x : opts().flags) if (x == f) return true;
    return false;
}

// ----------------------------------------------------------------------------
// Tiny JSON helpers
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

inline double to_d(float v) { return v; }
inline double to_d(double v) { return v; }
inline double to_d(__half v) { return (double)__half2float(v); }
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
    Failure(const std::string& m, bool f) : std::runtime_error(m), fatal(f) {}
};

inline std::string error_hint(cudaError_t e) {
    switch (e) {
        case cudaErrorIllegalAddress:
            return " Hint: some thread read or wrote memory outside of an allocation. Check your bounds guards "
                   "(compute-sanitizer below will usually tell you the exact line and thread).";
        case cudaErrorMisalignedAddress:
            return " Hint: a vector load/store (e.g. float4) used an address that is not aligned to its size.";
        case cudaErrorInvalidConfiguration:
            return " Hint: the launch configuration is invalid (too many threads per block, or too much shared memory).";
        case cudaErrorLaunchOutOfResources:
            return " Hint: the kernel needs more registers or shared memory than the block size allows.";
        case cudaErrorIllegalInstruction:
            return " Hint: often caused by __syncthreads() / warp intrinsics being called with an invalid mask or "
                   "by divergent barriers.";
        default:
            return "";
    }
}

// Check for launch errors and wait for the GPU. Throws pz::Failure on error.
inline void sync(const char* what = "kernel launch") {
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        // Is the error sticky (context is dead)? Then we must stop testing.
        cudaError_t again = cudaDeviceSynchronize();
        cudaGetLastError();
        throw Failure(std::string("CUDA error after ") + what + ": " + cudaGetErrorName(e) + " (" +
                          cudaGetErrorString(e) + ")." + error_hint(e),
                      again != cudaSuccess);
    }
}

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        cudaError_t again = cudaDeviceSynchronize();
        cudaGetLastError();
        throw Failure(std::string(what) + " failed: " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")." +
                          error_hint(e),
                      again != cudaSuccess);
    }
}

// ----------------------------------------------------------------------------
// Device buffer with canary guard zones on both sides.
//
// Outside of sanitizer mode, each buffer is surrounded by GUARD elements filled
// with the byte 0xA5. After a kernel runs we can check that nothing scribbled
// over them, which catches out-of-bounds writes that would otherwise be silent.
// Under compute-sanitizer the guards are disabled so it sees exact bounds.
// ----------------------------------------------------------------------------
template <class T>
class DBuf {
    T* base_ = nullptr;
    size_t n_ = 0, g_ = 0;

    void alloc(size_t n) {
        n_ = n;
        g_ = opts().sanitize ? 0 : 1024;
        // Normal runs keep 16 spare bytes. Under compute-sanitizer the allocation is EXACT, so memcheck
        // reports even a one-element out-of-bounds read.
        size_t bytes = (n_ + 2 * g_) * sizeof(T) + (opts().sanitize ? 0 : 16);
        if (bytes == 0) bytes = 1;
        ck(cudaMalloc(&base_, bytes), "cudaMalloc");
        ck(cudaMemset(base_, 0xA5, bytes), "cudaMemset");
    }

public:
    // Uninitialized: contents are the 0xA5 fill pattern (like real garbage memory).
    explicit DBuf(size_t n) { alloc(n); }
    DBuf(size_t n, T init) {
        alloc(n);
        std::vector<T> h(n, init);
        upload(h);
    }
    explicit DBuf(const std::vector<T>& h) {
        alloc(h.size());
        upload(h);
    }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { if (base_) cudaFree(base_); }

    // Overwrite the payload (not the guard zones) with a byte pattern. The arena fills outputs with 0x7F
    // (a huge float, a large int) so that a missing write or a missing "initialize the accumulator" is
    // not hidden by 0xA5A5A5A5 being nearly zero as a float.
    void fill_bytes(unsigned char v) { if (n_) ck(cudaMemset(ptr(), v, n_ * sizeof(T)), "cudaMemset"); }
    T* ptr() const { return base_ + g_; }
    size_t size() const { return n_; }

    void upload(const std::vector<T>& h) {
        if (h.size() != n_) throw Failure("internal: upload size mismatch", false);
        if (n_) ck(cudaMemcpy(ptr(), h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    std::vector<T> host() const {
        std::vector<T> h(n_);
        if (n_) ck(cudaMemcpy(h.data(), ptr(), n_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        return h;
    }
    // Returns the number of corrupted guard bytes. `where` gets "before"/"after".
    size_t guard_damage(std::string* where, long long* elem_offset) const {
        if (g_ == 0) return 0;
        size_t gb = g_ * sizeof(T);
        std::vector<unsigned char> lo(gb), hi(gb);
        ck(cudaMemcpy(lo.data(), base_, gb, cudaMemcpyDeviceToHost), "cudaMemcpy guard");
        ck(cudaMemcpy(hi.data(), base_ + g_ + n_, gb, cudaMemcpyDeviceToHost), "cudaMemcpy guard");
        size_t bad = 0;
        long long first_hi = -1, last_lo = -1;
        for (size_t i = 0; i < gb; ++i) {
            if (lo[i] != 0xA5) { ++bad; last_lo = (long long)i; }
            if (hi[i] != 0xA5) { ++bad; if (first_hi < 0) first_hi = (long long)i; }
        }
        if (bad) {
            if (first_hi >= 0) { *where = "after the end"; *elem_offset = first_hi / (long long)sizeof(T) + 1; }
            else { *where = "before the start"; *elem_offset = (long long)(g_ - last_lo / sizeof(T)); }
        }
        return bad;
    }
};

// ----------------------------------------------------------------------------
// Test registry & the "current test" record
// ----------------------------------------------------------------------------
struct TestCase {
    std::string name;
    int points;
    bool heavy;
    std::function<void()> fn;
    bool example = false;
};
inline std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }

// heavy = skipped under compute-sanitizer (large sizes / benchmarks)
// example = shown to the user as an example; selected by argv --examples (arena "Run")
inline void add_test(const std::string& name, int points, std::function<void()> fn, bool heavy = false,
                     bool example = false) {
    registry().push_back({name, points, heavy, std::move(fn), example});
}

struct Current {
    bool passed = true;
    std::vector<std::string> checks, shows, info, params;
};
inline Current*& cur() { static Current* c = nullptr; return c; }

inline void record_check(const std::string& label, bool ok, const std::string& msg, const std::string& extra = "") {
    if (!ok && cur()) cur()->passed = false;
    if (!cur()) return;
    std::string j = "{\"label\":" + jstr(label) + ",\"passed\":" + (ok ? "true" : "false") + ",\"message\":" + jstr(msg);
    if (!extra.empty()) j += "," + extra;
    cur()->checks.push_back(j + "}");
}

// Attach a key/value note shown with the test (e.g. launch configuration).
inline void info(const std::string& key, const std::string& value) {
    if (cur()) cur()->info.push_back("[" + jstr(key) + "," + jstr(value) + "]");
}
// Attach a problem parameter (e.g. a scalar's value) to the test record (arena).
inline void param(const std::string& key, const std::string& value) {
    if (cur()) cur()->params.push_back("[" + jstr(key) + "," + jstr(value) + "]");
}
inline std::string dim3s(dim3 d) {
    return "(" + std::to_string(d.x) + ", " + std::to_string(d.y) + ", " + std::to_string(d.z) + ")";
}
inline void launch_info(dim3 grid, dim3 block, size_t smem = 0) {
    info("grid (blocks)", dim3s(grid));
    info("block (threads)", dim3s(block));
    if (smem) info("dynamic shared mem", std::to_string(smem) + " bytes");
}

// Window of a (rows x cols) array, centred around (r0, c0), as a JSON matrix.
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

// Show an input array alongside the test result (small arrays only).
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

// Compare got vs expected elementwise: |got - exp| <= atol + rtol * |exp|.
// rows/cols only control how the diff is displayed (cols = -1 means 1D).
template <class T>
inline bool expect_close(const std::string& label, const std::vector<T>& got, const std::vector<T>& exp, int rows = 1,
                         int cols = -1, double atol = 1e-5, double rtol = 1e-5) {
    if (cols < 0) cols = (int)exp.size() / std::max(rows, 1);
    if (got.size() != exp.size()) {
        record_check(label, false, "internal: size mismatch");
        return false;
    }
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
            double err = std::isfinite(g) ? std::fabs(g - e) : INFINITY;
            max_err = std::max(max_err, err);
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
    if (nbad == 0) {
        msg = "all " + std::to_string(exp.size()) + " values match";
    } else {
        msg = std::to_string(nbad) + " of " + std::to_string(exp.size()) + " values are wrong (max error " +
              fmt_num(max_err) + "). First: " + label + idx_str(first, rows, cols) + " expected " +
              fmt_num(to_d(exp[first])) + " but got " + fmt_num(to_d(got[first]));
        unsigned char sent[sizeof(T)], sent2[sizeof(T)];
        memset(sent, 0xA5, sizeof(T));
        memset(sent2, 0x7F, sizeof(T));
        if (memcmp(&got[first], sent, sizeof(T)) == 0 || memcmp(&got[first], sent2, sizeof(T)) == 0)
            msg += " (the harness's fill pattern for uninitialized memory: never written?)";
    }
    record_check(label, nbad == 0, msg, extra);
    return nbad == 0;
}

template <class T>
inline bool expect_equal(const std::string& label, const std::vector<T>& got, const std::vector<T>& exp, int rows = 1,
                         int cols = -1) {
    return expect_close(label, got, exp, rows, cols, 0.0, 0.0);
}

// Result of a custom checker (arena). Shows the same expected/actual window as expect_close.
template <class T>
inline bool expect_custom(const std::string& label, bool ok, const std::string& msg, const std::vector<T>& got,
                          const std::vector<T>& exp, int rows = 1, int cols = -1) {
    if (cols < 0) cols = (int)exp.size() / std::max(rows, 1);
    int r0, c0, wr, wc;
    window_origin(rows, cols, -1, &r0, &c0, &wr, &wc);
    std::string extra = "\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) + "],\"origin\":[" +
                        std::to_string(r0) + "," + std::to_string(c0) + "],\"expected\":" +
                        window_json(exp, rows, cols, r0, c0, wr, wc) + ",\"actual\":" +
                        window_json(got, rows, cols, r0, c0, wr, wc) + ",\"bad\":[],\"n_bad\":" +
                        std::to_string(ok ? 0 : 1) + ",\"n\":" + std::to_string(exp.size());
    record_check(label, ok, ok ? (msg.empty() ? "output is valid" : msg) : msg, extra);
    return ok;
}

// Verify that no thread wrote outside of `buf`.
template <class T>
inline bool check_guards(const DBuf<T>& buf, const std::string& label) {
    std::string where;
    long long off = 0;
    size_t bad = buf.guard_damage(&where, &off);
    if (opts().sanitize) return true;
    if (bad) {
        record_check(label + " bounds", false,
                     "Out-of-bounds write! Something wrote " + where + " of `" + label + "` (about " +
                         std::to_string(off) + " element(s) " + (where[0] == 'a' ? "past the end" : "before it") +
                         "). On a real program this silently corrupts other data. Guard your index with a bounds check.");
        return false;
    }
    record_check(label + " bounds", true, "no out-of-bounds writes detected");
    return true;
}

inline void expect_true(const std::string& label, bool cond, const std::string& msg) { record_check(label, cond, msg); }

// ----------------------------------------------------------------------------
// Benchmarking (only runs when the test is otherwise passing and perf is on)
// ----------------------------------------------------------------------------
// iters < 0: choose automatically (fewer iterations for slow launches).
// before: optional, runs OUTSIDE the timed region before each launch (e.g. restore an in-place buffer).
inline void bench(const std::string& name, double bytes, double flops, const std::function<void()>& launch,
                  int iters = 30, const std::function<void()>& before = nullptr) {
    if (!opts().perf || !cur() || !cur()->passed) return;
    for (int i = 0; i < 3; ++i) { if (before) before(); launch(); }
    sync("benchmark warmup");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    if (iters < 0) {
        if (before) before();
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float t = 0;
        cudaEventElapsedTime(&t, a, b);
        iters = t < 5 ? 50 : (t < 50 ? 20 : 7);
    }
    std::vector<float> ts;
    for (int i = 0; i < iters; ++i) {
        if (before) { before(); cudaDeviceSynchronize(); }
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        ts.push_back(ms);
    }
    sync("benchmark");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    double ms = ts[ts.size() / 2];
    std::string j = "{\"type\":\"perf\",\"name\":" + jstr(name) + ",\"ms\":" + jnum(ms) + ",\"min_ms\":" + jnum(ts[0]);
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

// Random small integers stored as floats: sums stay exact, which makes
// expected values reproducible regardless of summation order.
inline std::vector<float> rand_ints(size_t n, int lo, int hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = (float)d(g);
    return v;
}

inline unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }

// ----------------------------------------------------------------------------
// Main driver
// ----------------------------------------------------------------------------
inline int run_all(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sanitize") { opts().sanitize = true; opts().perf = false; }
        else if (a == "--no-perf") opts().perf = false;
        else if (a == "--only" && i + 1 < argc) opts().only = argv[++i];
        else if (a == "--examples") opts().examples_only = true;
        else if (a == "--stop-on-fail") opts().stop_on_fail = true;
        else opts().flags.push_back(a);
    }

    int dev = 0;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        emit("{\"type\":\"fatal\",\"message\":\"No CUDA device available\"}");
        return 3;
    }
    emit("{\"type\":\"device\",\"name\":" + jstr(p.name) + ",\"cc\":\"" + std::to_string(p.major) + "." +
         std::to_string(p.minor) + "\",\"sms\":" + std::to_string(p.multiProcessorCount) +
         ",\"smem_per_block\":" + std::to_string(p.sharedMemPerBlock) + "}");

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
        } catch (const Failure& f) {
            record_check("runtime", false, f.what());
            fatal = f.fatal;
            fatal_msg = f.what();
        } catch (const std::exception& e) {
            record_check("runtime", false, std::string("exception: ") + e.what());
        }
        if (c.checks.empty()) record_check("result", false, "internal: test recorded no checks");
        std::string j = "{\"type\":\"test\",\"name\":" + jstr(t.name) + ",\"points\":" + std::to_string(t.points) +
                        ",\"passed\":" + (c.passed ? "true" : "false") + ",\"checks\":[";
        for (size_t i = 0; i < c.checks.size(); ++i) j += (i ? "," : "") + c.checks[i];
        j += "],\"shows\":[";
        for (size_t i = 0; i < c.shows.size(); ++i) j += (i ? "," : "") + c.shows[i];
        j += "],\"info\":[";
        for (size_t i = 0; i < c.info.size(); ++i) j += (i ? "," : "") + c.info[i];
        j += "],\"params\":[";
        for (size_t i = 0; i < c.params.size(); ++i) j += (i ? "," : "") + c.params[i];
        j += std::string("],\"heavy\":") + (t.heavy ? "true" : "false") + ",\"example\":" + (t.example ? "true" : "false");
        emit(j + "}");
        cur() = nullptr;
        if (fatal) {
            emit("{\"type\":\"fatal\",\"message\":" +
                 jstr("The CUDA context was corrupted by this error, so the remaining tests could not run. " +
                      fatal_msg) +
                 "}");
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

}  // namespace pz
