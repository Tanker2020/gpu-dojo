#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct Stats).
struct Stats;
Stats* stats_create(int window);
void stats_push(Stats* s, const float* h_batch, int n);
void stats_query(Stats* s, double* all, double* recent);
void stats_destroy(Stats* s);

namespace drv {
struct Op { char t; int b; };                       // 'P' push batches[b], 'Q' query
struct Plan {
    int window;
    std::vector<std::vector<float>> batches;
    std::vector<Op> ops;
    std::vector<std::array<double, 10>> expect;     // per query: all[5], recent[5]
};
static const char* FIELD[5] = {"count", "mean", "variance", "min", "max"};

static void precompute(Plan& p) {
    RefStats ref(p.window);
    p.expect.clear();
    for (auto& o : p.ops) {
        if (o.t == 'P') ref.push(p.batches[o.b].data(), (int)p.batches[o.b].size());
        else { std::array<double, 10> e; ref.query(e.data(), e.data() + 5); p.expect.push_back(e); }
    }
}

static bool close_enough(int f, double got, double e, double scale) {
    if (f == 0 || f == 3 || f == 4) return got == e;                 // count, min, max: exact
    if (f == 1) return std::fabs(got - e) <= 1e-9 * std::max(std::fabs(e), scale);
    return std::fabs(got - e) <= 1e-8 * e + 1e-30;                   // variance
}

// Runs the plan through the user's API. check=false: only issue the calls (benchmark).
static std::string play(const Plan& p, bool check) {
    Stats* s = stats_create(p.window);
    std::string err;
    int qi = 0, pushes = 0;
    for (auto& o : p.ops) {
        if (o.t == 'P') { stats_push(s, p.batches[o.b].data(), (int)p.batches[o.b].size()); ++pushes; continue; }
        double got[10];
        for (int i = 0; i < 10; ++i) got[i] = -777;
        stats_query(s, got, got + 5);
        if (check && err.empty()) {
            const auto& e = p.expect[qi];
            for (int k = 0; k < 2 && err.empty(); ++k)
                for (int f = 0; f < 5; ++f) {
                    double scale = std::sqrt(e[5 * k + 2]);
                    if (!close_enough(f, got[5 * k + f], e[5 * k + f], scale)) {
                        char buf[300];
                        snprintf(buf, sizeof buf, "query #%d (after %d pushes), %s.%s = %.12g, expected %.12g", qi + 1, pushes,
                                 k ? "recent" : "all", FIELD[f], got[5 * k + f], e[5 * k + f]);
                        err = buf; break;
                    }
                }
        }
        ++qi;
    }
    stats_destroy(s);
    return err;
}

static void run(const std::string& name, Plan& p, bool heavy = false, bool show = false) {
    precompute(p);
    double pushed = 0, maxn = 0; int pushes = 0, queries = 0;
    for (auto& o : p.ops) {
        if (o.t == 'P') { ++pushes; pushed += 4.0 * p.batches[o.b].size(); maxn = std::max<double>(maxn, p.batches[o.b].size()); }
        else ++queries;
    }
    pz::param("window", std::to_string(p.window)); pz::param("pushes", std::to_string(pushes)); pz::param("queries", std::to_string(queries));
    if (show) {
        std::string s = "stats_create(" + std::to_string(p.window) + ")  ";
        for (auto& o : p.ops) {
            if (o.t == 'Q') { s += "query  "; continue; }
            s += "push([";
            for (size_t i = 0; i < p.batches[o.b].size(); ++i) s += (i ? "," : "") + pz::fmt_num(p.batches[o.b][i]);
            s += "])  ";
        }
        pz::info("operations", s);
    }
    arena::var("window", p.window); arena::var("pushes", pushes); arena::var("queries", queries);
    arena::var("pushed_bytes", pushed); arena::var("max_batch_bytes", 4 * maxn);
    arena::var("lg_max_batch", std::ceil(std::log2(maxn + 1)));
    std::string err;
    arena::tracked(name, [&] { err = play(p, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every query matched the reference" : err);
    if (heavy) arena::bench_wall(name, pushed, 0, [&] { play(p, false); }, 5);
}

static std::vector<float> gauss(std::mt19937& g, int n, double mean, double sd) {
    std::normal_distribution<double> d(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = (float)d(g);
    return v;
}
static std::vector<float> uni(std::mt19937& g, int n, double lo, double hi) {
    std::uniform_real_distribution<double> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = (float)d(g);
    return v;
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    // Example 1: window 2.
    pz::add_test("Example 1", 1, [] {
        Plan p; p.window = 2;
        p.batches = {{1, 2, 3}, {4, 5}, {10}};
        p.ops = {{'P', 0}, {'Q', 0}, {'P', 1}, {'P', 2}, {'Q', 0}};
        run("Example 1", p, false, true);
    }, false, true);
    // Example 2: window 1, an empty batch, then single batches.
    pz::add_test("Example 2", 1, [] {
        Plan p; p.window = 1;
        p.batches = {{}, {7}, {-2, 2}};
        p.ops = {{'P', 0}, {'Q', 0}, {'P', 1}, {'P', 2}, {'Q', 0}};
        run("Example 2", p, false, true);
    }, false, true);
    pz::add_test("Large offset: mean 100,000, standard deviation 1", 1, [] {
        std::mt19937 g(11);
        Plan p; p.window = 4;
        for (int i = 0; i < 40; ++i) { p.batches.push_back(gauss(g, 5000, 100000.0, 1.0)); p.ops.push_back({'P', i}); if (i % 5 == 4) p.ops.push_back({'Q', 0}); }
        run("Large offset: mean 100,000, standard deviation 1", p);
    });
    pz::add_test("A huge value leaves the window (min / max must come back down)", 1, [] {
        std::mt19937 g(12);
        Plan p; p.window = 3;
        auto b0 = uni(g, 500, -1, 1); b0[17] = 1e9f; b0[400] = -1e9f;
        p.batches.push_back(b0);
        for (int i = 1; i < 8; ++i) p.batches.push_back(uni(g, 300 + i, -5, 5));
        for (int i = 0; i < 8; ++i) { p.ops.push_back({'P', i}); p.ops.push_back({'Q', 0}); }
        run("A huge value leaves the window (min / max must come back down)", p);
    });
    pz::add_test("Empty batches count as pushes", 1, [] {
        std::mt19937 g(13);
        Plan p; p.window = 2;
        p.batches = {uni(g, 100, 0, 10), {}, {}, uni(g, 7, 20, 30), {}};
        for (int i = 0; i < 5; ++i) { p.ops.push_back({'P', i}); p.ops.push_back({'Q', 0}); }
        run("Empty batches count as pushes", p);
    });
    pz::add_test("Every batch is larger than the one before (sizes 1, 21, 41, ... 5,981)", 1, [] {
        std::mt19937 g(14);
        Plan p; p.window = 16;
        for (int i = 0; i < 300; ++i) { p.batches.push_back(uni(g, 20 * i + 1, -100, 100)); p.ops.push_back({'P', i}); if (i % 50 == 49) p.ops.push_back({'Q', 0}); }
        run("Every batch is larger than the one before (sizes 1, 21, 41, ... 5,981)", p);
    });
    pz::add_test("Window larger than the number of pushes (window = 1024)", 1, [] {
        std::mt19937 g(15);
        Plan p; p.window = 1024;
        for (int i = 0; i < 50; ++i) { p.batches.push_back(uni(g, (int)(g() % 301), -50, 80)); p.ops.push_back({'P', i}); if (i % 7 == 0) p.ops.push_back({'Q', 0}); }
        p.ops.push_back({'Q', 0});
        run("Window larger than the number of pushes (window = 1024)", p);
    });
    pz::add_test("120 random batches, sizes 1 .. 100,000", 1, [] {
        std::mt19937 g(16);
        Plan p; p.window = 7;
        for (int i = 0; i < 120; ++i) {
            int n = 1 + (int)std::exp((g() & 0xFFFF) / 65536.0 * std::log(100000.0));
            p.batches.push_back(gauss(g, n, (double)(int)(g() % 2000) - 1000.0, 1.0 + (g() % 100)));
            p.ops.push_back({'P', i}); if (i % 10 == 9) p.ops.push_back({'Q', 0});
        }
        run("120 random batches, sizes 1 .. 100,000", p);
    });
    pz::add_test("10,000 pushes (mostly 64..4,096 values, 0.5% of 262,144), a query every 10 pushes", 1, [] {
        std::mt19937 g(17);
        Plan p; p.window = 64;
        for (int i = 0; i < 10000; ++i) {
            int n = (g() % 200 == 0) ? 262144 : 64 + (int)(g() % 4033);
            p.batches.push_back(uni(g, n, 40.0, 60.0));
            p.ops.push_back({'P', i}); if (i % 10 == 9) p.ops.push_back({'Q', 0});
        }
        run("10,000 pushes (mostly 64..4,096 values, 0.5% of 262,144), a query every 10 pushes", p, true);
    }, true);
    return pz::run_all(argc, argv);
}
