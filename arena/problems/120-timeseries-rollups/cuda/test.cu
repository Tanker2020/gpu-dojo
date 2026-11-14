#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct TS).
struct TS;
TS* ts_create(int num_sensors, int num_buckets, int bucket_width);
void ts_ingest(TS* ts, const int* h_sensor, const int* h_time, const float* h_value, int n);
void ts_query(TS* ts, int q, const int* h_s_lo, const int* h_s_hi, const int* h_b_lo, const int* h_b_hi,
              long long* h_count, double* h_sum, float* h_min, float* h_max);
void ts_destroy(TS* ts);

namespace drv {
typedef std::vector<int> VI;
typedef std::vector<float> VF;
struct Op { char t; VI a, b, c, d; VF v; std::vector<TSRes> exp; };   // I ingest (a = sensor, b = time, v = value), Q query (a,b,c,d = slo,shi,blo,bhi)

struct Seq {
    int S, B, W;
    std::vector<Op> ops;
    RefTS ref;
    std::mt19937 g;
    bool fast = false;                // use the reference's O(1) rectangle sums (the big test)
    int calls = 0, max_batch = 1;
    double in_bytes = 0, out_bytes = 0;
    Seq(int s, int b, int w, unsigned seed) : S(s), B(b), W(w), ref(s, b, w), g(seed) {}
    float rval(int range = 64) { return (float)((int)(g() % (2 * range * 16 + 1)) - range * 16) / 16.0f; }     // multiples of 1/16: sums are exact
    void ingest(const VI& sensor, const VI& time, const VF& val) {
        Op o; o.t = 'I'; o.a = sensor; o.b = time; o.v = val;
        ref.ingest(sensor.data(), time.data(), val.data(), (int)sensor.size());
        in_bytes += 12.0 * sensor.size(); max_batch = std::max<int>(max_batch, (int)sensor.size()); ++calls; ops.push_back(std::move(o));
    }
    void ingest_random(int n, int range = 64) {
        VI s(n), t(n); VF v(n);
        for (int i = 0; i < n; ++i) { s[i] = (int)(g() % S); t[i] = (int)(g() % ((long long)B * W)); v[i] = rval(range); }
        ingest(s, t, v);
    }
    void query(const VI& slo, const VI& shi, const VI& blo, const VI& bhi) {
        Op o; o.t = 'Q'; o.a = slo; o.b = shi; o.c = blo; o.d = bhi;
        for (size_t i = 0; i < slo.size(); ++i) o.exp.push_back(fast ? ref.query_fast(slo[i], shi[i], blo[i], bhi[i]) : ref.query(slo[i], shi[i], blo[i], bhi[i]));
        in_bytes += 16.0 * slo.size(); out_bytes += 24.0 * slo.size(); max_batch = std::max<int>(max_batch, (int)slo.size()); ++calls; ops.push_back(std::move(o));
    }
    void query_random(int q, bool wide = true) {
        VI a(q), b(q), c(q), d(q);
        for (int i = 0; i < q; ++i) {
            int s0 = (int)(g() % S), s1 = (int)(g() % S), b0 = (int)(g() % B), b1 = (int)(g() % B);
            if (!wide && g() % 2) { s1 = std::min(S - 1, s0 + (int)(g() % 3)); b1 = std::min(B - 1, b0 + (int)(g() % 40)); }
            a[i] = std::min(s0, s1); b[i] = std::max(s0, s1); c[i] = std::min(b0, b1); d[i] = std::max(b0, b1);
        }
        query(a, b, c, d);
    }
};

static std::string play(const Seq& s, bool check) {
    TS* ts = ts_create(s.S, s.B, s.W);
    std::string err;
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        if (o.t == 'I') ts_ingest(ts, o.a.data(), o.b.data(), o.v.data(), (int)o.a.size());
        else {
            size_t q = o.a.size();
            std::vector<long long> cnt(q + 8, -777); std::vector<double> sum(q + 8, -777.0); VF mn(q + 8, -777.f), mx(q + 8, -777.f);
            ts_query(ts, (int)q, o.a.data(), o.b.data(), o.c.data(), o.d.data(), cnt.data(), sum.data(), mn.data(), mx.data());
            if (check && err.empty()) {
                for (size_t i = 0; i < q && err.empty(); ++i) {
                    const TSRes& e = o.exp[i];
                    if (cnt[i] != e.cnt || sum[i] != e.sum || mn[i] != e.mn || mx[i] != e.mx) {
                        char b[400];
                        snprintf(b, sizeof b, "op %d, query %zu (sensors %d..%d, buckets %d..%d): got count=%lld sum=%.10g min=%.9g max=%.9g, expected count=%lld sum=%.10g min=%.9g max=%.9g",
                                 step, i, o.a[i], o.b[i], o.c[i], o.d[i], cnt[i], sum[i], mn[i], mx[i], e.cnt, e.sum, e.mn, e.mx);
                        err = b;
                    }
                }
                bool canary = true;
                for (int i = 0; i < 8; ++i) canary &= (cnt[q + i] == -777 && sum[q + i] == -777.0 && mn[q + i] == -777.f && mx[q + i] == -777.f);
                if (err.empty() && !canary) err = "op " + std::to_string(step) + ": ts_query wrote past the end of its q-element output arrays";
            }
        }
    }
    ts_destroy(ts);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("sensors x buckets", std::to_string(s.S) + " x " + std::to_string(s.B)); pz::param("bucket width", std::to_string(s.W)); pz::param("calls", std::to_string(s.calls));
    if (show) {
        std::string t = "ts_create(" + std::to_string(s.S) + " sensors, " + std::to_string(s.B) + " buckets, width " + std::to_string(s.W) + ")  ";
        for (auto& o : s.ops) {
            if (o.t == 'I') {
                t += "ingest([";
                for (size_t i = 0; i < o.a.size(); ++i) { char b[64]; snprintf(b, sizeof b, "%s(s%d, t%d, %g)", i ? ", " : "", o.a[i], o.b[i], o.v[i]); t += b; }
                t += "])  ";
            } else {
                for (size_t i = 0; i < o.a.size(); ++i) {
                    char b[200]; const TSRes& e = o.exp[i];
                    snprintf(b, sizeof b, "query(sensors %d..%d, buckets %d..%d) -> count=%lld sum=%g min=%g max=%g  ", o.a[i], o.b[i], o.c[i], o.d[i], e.cnt, e.sum, e.mn, e.mx);
                    t += b;
                }
            }
        }
        pz::info("operations", t);
    }
    arena::var("grid_bytes", 24.0 * s.S * s.B); arena::var("max_batch", s.max_batch); arena::var("calls", s.calls + 2);
    arena::var("lg", std::ceil(std::log2((double)s.max_batch + 1)));
    arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every query matched the reference" : err);
    if (heavy) arena::bench_wall(name, s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        Seq s(3, 4, 10, 1);
        s.ingest({0, 1, 0, 2, 1}, {5, 12, 7, 39, 15}, {2, -1, 4, 0.5f, 3});
        s.query({0, 2, 0, 0}, {1, 2, 2, 0}, {0, 3, 2, 3}, {1, 3, 3, 3});
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s(2, 2, 100, 2);
        s.ingest({1, 1}, {150, 199}, {-3, -5});
        s.query({0, 1}, {1, 1}, {0, 1}, {1, 1});
        s.ingest({1, 0}, {120, 99}, {-4, 7});
        s.query({0, 1, 0}, {1, 1, 0}, {1, 1, 0}, {1, 1, 1});
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Only negative values, only positive values, zeros (min and max start values)", 1, [] {
        Seq s(4, 8, 5, 3);
        s.ingest({0, 0, 1, 2}, {1, 2, 7, 12}, {-5, -2, -9, -0.5f});
        s.ingest({3, 3, 3}, {33, 34, 35}, {3, 8, 1});
        s.ingest({0, 1}, {20, 21}, {0, 0});
        s.query({0, 0, 1, 2, 3, 0, 0}, {3, 0, 1, 2, 3, 3, 0}, {0, 0, 0, 0, 0, 3, 6}, {7, 0, 7, 7, 7, 7, 7});
        run("Only negative values, only positive values, zeros (min and max start values)", s);
    });
    pz::add_test("Bucket boundaries: times 0, W-1, W and the last valid time", 1, [] {
        Seq s(3, 20, 60, 4);
        VI sn, tm; VF vl;
        for (int b = 0; b < 20; ++b) for (int dt : {0, 59}) { sn.push_back(b % 3); tm.push_back(b * 60 + dt); vl.push_back((float)(b * 2 + (dt ? 1 : 0)) - 20); }
        s.ingest(sn, tm, vl);
        VI a, bb, c, d;
        for (int b = 0; b < 20; ++b) { a.push_back(0); bb.push_back(2); c.push_back(b); d.push_back(b); }
        a.push_back(0); bb.push_back(2); c.push_back(0); d.push_back(19);
        s.query(a, bb, c, d);
        run("Bucket boundaries: times 0, W-1, W and the last valid time", s);
    });
    pz::add_test("Every bucket range [lo, hi] of a 130-bucket grid, three sensor ranges", 1, [] {
        Seq s(5, 130, 3, 5);
        s.ingest_random(4000, 32);
        VI a, bb, c, d;
        for (int lo = 0; lo < 130; ++lo) for (int hi = lo; hi < 130; ++hi) {
            int sr = (lo * 7 + hi) % 3;
            a.push_back(sr == 0 ? 0 : sr == 1 ? 1 : 2); bb.push_back(sr == 0 ? 4 : sr == 1 ? 1 : 3); c.push_back(lo); d.push_back(hi);
        }
        s.query(a, bb, c, d);
        run("Every bucket range [lo, hi] of a 130-bucket grid, three sensor ranges", s);
    });
    pz::add_test("Single sensor, all sensors, first and last sensor", 1, [] {
        Seq s(37, 90, 7, 6);
        s.ingest_random(5000);
        VI a, bb, c, d;
        for (int sr = 0; sr < 6; ++sr) { a.push_back(sr == 0 ? 0 : sr == 1 ? 36 : sr == 2 ? 0 : sr == 3 ? 17 : sr == 4 ? 1 : 35); bb.push_back(sr == 0 ? 0 : sr == 1 ? 36 : sr == 2 ? 36 : sr == 3 ? 17 : sr == 4 ? 35 : 36); c.push_back(0); d.push_back(89); }
        for (int sr = 0; sr < 6; ++sr) { a.push_back(sr * 6); bb.push_back(sr * 6 + 5); c.push_back(sr * 15); d.push_back(sr * 15 + 14); }
        s.query(a, bb, c, d);
        run("Single sensor, all sensors, first and last sensor", s);
    });
    pz::add_test("Ingest and query interleaved: later readings must show up in every level", 1, [] {
        Seq s(20, 200, 10, 7);
        for (int r = 0; r < 30; ++r) { s.ingest_random(1 + (int)(s.g() % 200)); s.query_random(40); }
        run("Ingest and query interleaved: later readings must show up in every level", s);
    });
    pz::add_test("A hot cell: 150,000 readings in 3 cells, duplicates everywhere", 1, [] {
        Seq s(4, 64, 100, 8);
        VI sn, tm; VF vl;
        for (int i = 0; i < 150000; ++i) { int k = (int)(s.g() % 3); sn.push_back(k == 2 ? 3 : 1); tm.push_back(k == 0 ? 5 : k == 1 ? 6399 : 3200); vl.push_back(s.rval(300)); }
        s.ingest(sn, tm, vl);
        s.query({1, 3, 0, 1, 1}, {1, 3, 3, 3, 1}, {0, 32, 0, 63, 63}, {0, 32, 63, 63, 63});
        run("A hot cell: 150,000 readings in 3 cells, duplicates everywhere", s);
    });
    pz::add_test("Large sums: 400,000 readings of magnitude up to 4,096 (float sums would lose bits)", 1, [] {
        Seq s(3, 50, 1000, 9);
        VI sn, tm; VF vl;
        for (int i = 0; i < 400000; ++i) { sn.push_back((int)(s.g() % 3)); tm.push_back((int)(s.g() % 50000)); vl.push_back(4000.0f + s.rval(96)); }
        s.ingest(sn, tm, vl);
        s.query({0, 0, 1, 2}, {2, 0, 1, 2}, {0, 0, 10, 49}, {49, 49, 20, 49});
        run("Large sums: 400,000 readings of magnitude up to 4,096 (float sums would lose bits)", s);
    });
    pz::add_test("Empty ingest and query batches, queries before any reading", 1, [] {
        Seq s(6, 12, 3, 10);
        s.query({0, 5}, {5, 5}, {0, 11}, {11, 11}); s.ingest({}, {}, {}); s.query({}, {}, {}, {}); s.query({2}, {2}, {4}, {4});
        s.ingest({2}, {13}, {1.5f}); s.query({2, 2}, {2, 2}, {4, 5}, {4, 5}); s.ingest({}, {}, {}); s.query({0}, {5}, {0}, {11});
        run("Empty ingest and query batches, queries before any reading", s);
    });
    pz::add_test("Random grid: 500 sensors x 1,000 buckets, 100,000 readings, 2,000 queries of all shapes", 1, [] {
        Seq s(500, 1000, 15, 11);
        s.ingest_random(60000); s.query_random(1000, false); s.ingest_random(40000); s.query_random(500); s.query_random(500, false);
        run("Random grid: 500 sensors x 1,000 buckets, 100,000 readings, 2,000 queries of all shapes", s);
    });
    pz::add_test("Dashboard: 2,000 sensors x 2,048 one-minute buckets, 3 million readings, 12,000 range queries", 1, [] {
        Seq s(2000, 2048, 60, 12);
        s.fast = true;
        for (int b = 0; b < 4; ++b) s.ingest_random(500000, 100);
        for (int b = 0; b < 5; ++b) s.query_random(1200);
        for (int b = 0; b < 2; ++b) s.ingest_random(500000, 100);
        for (int b = 0; b < 5; ++b) s.query_random(1200);
        // sanity: the reference's fast path must agree with its brute-force path (checked on a sample, outside the timed region)
        for (int i = 0; i < 60; ++i) {
            int s0 = (int)(s.g() % 2000), s1 = std::min(1999, s0 + (int)(s.g() % 40)), b0 = (int)(s.g() % 2048), b1 = std::min(2047, b0 + (int)(s.g() % 600));
            TSRes f = s.ref.query_fast(s0, s1, b0, b1), r = s.ref.query(s0, s1, b0, b1);
            if (f.cnt != r.cnt || f.sum != r.sum || f.mn != r.mn || f.mx != r.mx) throw pz::Failure("internal: reference fast path disagrees with brute force", false);
        }
        run("Dashboard: 2,000 sensors x 2,048 one-minute buckets, 3 million readings, 12,000 range queries", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
