#include "harness.cuh"
#include "design.cuh"
#include "reference.h"
#include <cfloat>

// The API under test (the solver defines struct PQ).
struct PQ;
PQ* pq_create();
void pq_push(PQ* q, const float* h_scores, const int* h_ids, int n);
int pq_pop_top(PQ* q, int k, int* h_out_ids, float* h_out_scores);
int pq_size(PQ* q);
void pq_destroy(PQ* q);

namespace drv {
typedef std::vector<float> VF;
typedef std::vector<int> VI;
struct Op { char t; VF scores; VI ids; int k = 0, ecount = 0; VI eids; VF escores; int esize = 0; };   // U push, P pop, Z size

// Operation sequence + expected results (computed by the reference while the sequence is built).
struct Seq {
    std::vector<Op> ops;
    RefPQ ref;
    VI freeids; int next_id = 0;
    int peak_size = 0, max_batch = 0, calls = 0;
    double in_bytes = 0, out_bytes = 0;
    void push(const VF& s, const VI& id) {
        Op o; o.t = 'U'; o.scores = s; o.ids = id; ref.push(s.data(), id.data(), (int)id.size());
        in_bytes += 8.0 * id.size(); max_batch = std::max<int>(max_batch, (int)id.size()); ++calls; peak_size = std::max(peak_size, ref.size());
        ops.push_back(std::move(o));
    }
    // n new items; ids come from the ids popped earlier (shuffled) first, then fresh ones
    VI take_ids(std::mt19937& g, int n, bool reuse = true) {
        VI r;
        if (reuse) { std::shuffle(freeids.begin(), freeids.end(), g); }
        while ((int)r.size() < n) { if (reuse && !freeids.empty()) { r.push_back(freeids.back()); freeids.pop_back(); } else r.push_back(next_id++); }
        return r;
    }
    void pop(int k) {
        Op o; o.t = 'P'; o.k = k; o.eids.resize(k + 1); o.escores.resize(k + 1);
        o.ecount = ref.pop(k, o.eids.data(), o.escores.data());
        o.eids.resize(o.ecount); o.escores.resize(o.ecount);
        for (int id : o.eids) freeids.push_back(id);
        out_bytes += 8.0 * o.ecount; ++calls; ops.push_back(std::move(o));
    }
    void size() { Op o; o.t = 'Z'; o.esize = ref.size(); ++calls; ops.push_back(std::move(o)); }
};

static std::string play(const Seq& s, bool check) {
    PQ* q = pq_create();
    std::string err;
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        if (o.t == 'U') pq_push(q, o.scores.data(), o.ids.data(), (int)o.ids.size());
        else if (o.t == 'Z') {
            int z = pq_size(q);
            if (check && err.empty() && z != o.esize) { char b[160]; snprintf(b, sizeof b, "op %d: pq_size() = %d, expected %d", step, z, o.esize); err = b; }
        } else {
            std::vector<int> gi(o.k + 16, 0x7F7F7F7F); std::vector<float> gs(o.k + 16, 3.0e38f);
            int c = pq_pop_top(q, o.k, gi.data(), gs.data());
            if (check && err.empty()) {
                char b[300];
                if (c != o.ecount) { snprintf(b, sizeof b, "op %d: pq_pop_top(k = %d) returned %d, expected %d", step, o.k, c, o.ecount); err = b; }
                for (int i = 0; i < o.ecount && err.empty(); ++i)
                    if (gi[i] != o.eids[i] || gs[i] != o.escores[i]) {
                        snprintf(b, sizeof b, "op %d (pop k = %d): rank %d: got id %d score %g, expected id %d score %g%s", step, o.k, i, gi[i], gs[i], o.eids[i], o.escores[i],
                                 gs[i] == o.escores[i] ? "  (equal scores: the LOWER id must come first)" : "");
                        err = b;
                    }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (gi[o.k + i] == 0x7F7F7F7F && gs[o.k + i] == 3.0e38f);
                if (err.empty() && !canary) { snprintf(b, sizeof b, "op %d: pq_pop_top wrote past the end of its k-element output arrays", step); err = b; }
            }
        }
    }
    pq_destroy(q);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("operations", std::to_string(s.ops.size())); pz::param("largest queue", std::to_string(s.peak_size));
    if (show) {
        std::string t = "pq_create()  ";
        auto fl = [](const VF& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) { char b[32]; snprintf(b, sizeof b, "%g", v[i]); r += (i ? "," : "") + std::string(b); } return r + "]"; };
        auto il = [](const VI& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]); return r + "]"; };
        for (auto& o : s.ops) {
            if (o.t == 'U') t += "push(scores=" + fl(o.scores) + ", ids=" + il(o.ids) + ")  ";
            else if (o.t == 'Z') t += "size() -> " + std::to_string(o.esize) + "  ";
            else t += "pop_top(" + std::to_string(o.k) + ") -> ids=" + il(o.eids) + " scores=" + fl(o.escores) + "  ";
        }
        pz::info("operations", t);
    }
    arena::var("peak_size", s.peak_size); arena::var("max_batch", s.max_batch); arena::var("calls", s.calls + 2);
    arena::var("lg", std::ceil(std::log2((double)s.peak_size + s.max_batch + 1)));
    arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every pop and size() matched the reference" : err);
    if (heavy) arena::bench_wall(name, s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}

static float rscore(std::mt19937& g) { return (float)((int)(g() % 2000001) - 1000000) / 64.0f; }
static VF rscores(std::mt19937& g, size_t n) { VF v(n); for (auto& x : v) x = rscore(g); return v; }
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        Seq s;
        s.push({3, 1, 4, 1, 5}, {10, 11, 12, 13, 14}); s.pop(2); s.push({4}, {9}); s.pop(3); s.size();
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s;
        s.push({2, 2, 2, 2}, {7, 3, 9, 5}); s.pop(2); s.pop(10); s.pop(1); s.size();
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Ties everywhere: scores from {0,1,2}, ties split across several pops", 1, [] {
        std::mt19937 g(171); Seq s;
        for (int b = 0; b < 6; ++b) {
            VF sc(400); for (auto& x : sc) x = (float)(g() % 3);
            s.push(sc, s.take_ids(g, 400));
            s.pop(37 + b * 11); s.pop(1); s.pop(150);
        }
        s.pop(4096); s.size();
        run("Ties everywhere: scores from {0,1,2}, ties split across several pops", s);
    });
    pz::add_test("Extreme and negative scores: -FLT_MAX, FLT_MAX, tiny, negative, zero", 1, [] {
        std::mt19937 g(172); Seq s;
        VF sc{-FLT_MAX, FLT_MAX, 1e-30f, -1e-30f, 0.0f, -1.0f, 1.0f, 1e30f, -1e30f, FLT_MIN, -FLT_MIN, 0.0f, FLT_MAX, -FLT_MAX};
        VI ids = s.take_ids(g, (int)sc.size(), false);
        s.push(sc, ids); s.pop(3); s.pop(4); s.size();
        VF sc2 = rscores(g, 300); for (int i = 0; i < 300; i += 7) sc2[i] = -sc2[i] * 1e20f;
        s.push(sc2, s.take_ids(g, 300)); s.pop(100); s.pop(100); s.pop(4096);
        run("Extreme and negative scores: -FLT_MAX, FLT_MAX, tiny, negative, zero", s);
    });
    pz::add_test("Empty queue, k = 0, empty pushes, pop more than the size", 1, [] {
        std::mt19937 g(173); Seq s;
        s.pop(5); s.size(); s.push({}, {}); s.pop(0); s.push({1.5f}, {4}); s.pop(0); s.size(); s.pop(3); s.pop(1); s.size();
        s.push(rscores(g, 20), s.take_ids(g, 20)); s.pop(0); s.pop(100); s.pop(100); s.size();
        run("Empty queue, k = 0, empty pushes, pop more than the size", s);
    });
    pz::add_test("Ids come back: popped ids are pushed again with new scores", 1, [] {
        std::mt19937 g(174); Seq s;
        s.push(rscores(g, 500), s.take_ids(g, 500));
        for (int r = 0; r < 30; ++r) { s.pop(40); s.push(rscores(g, 35), s.take_ids(g, 35)); if (r % 5 == 0) s.size(); }
        s.pop(4096); s.size();
        run("Ids come back: popped ids are pushed again with new scores", s);
    });
    pz::add_test("A late batch beats everything: new items better than the ones already popped", 1, [] {
        std::mt19937 g(175); Seq s;
        VF low(600); for (auto& x : low) x = (float)(g() % 1000);
        s.push(low, s.take_ids(g, 600)); s.pop(200); s.pop(200);
        VF top(50); for (auto& x : top) x = 5000.0f + (float)(g() % 10);
        s.push(top, s.take_ids(g, 50)); s.pop(60);
        s.push(low, s.take_ids(g, 600)); s.pop(1); s.push({1e6f}, s.take_ids(g, 1)); s.pop(2); s.pop(4096);
        run("A late batch beats everything: new items better than the ones already popped", s);
    });
    pz::add_test("Growth: from empty to 60,000 items in 12 batches, then drain in chunks of 4,096", 1, [] {
        std::mt19937 g(176); Seq s;
        for (int b = 0; b < 12; ++b) { s.push(rscores(g, 5000), s.take_ids(g, 5000)); if (b % 3 == 2) s.pop(777); }
        for (int r = 0; r < 14; ++r) s.pop(4096);
        s.size();
        run("Growth: from empty to 60,000 items in 12 batches, then drain in chunks of 4,096", s);
    });
    pz::add_test("Fuzz: 250 random operations, small queue, many duplicate scores", 1, [] {
        std::mt19937 g(177); Seq s;
        for (int step = 0; step < 250; ++step) {
            int r = (int)(g() % 10);
            if (r < 4) { int n = (int)(g() % 60); VF sc(n); for (auto& x : sc) x = (float)((int)(g() % 21) - 10); s.push(sc, s.take_ids(g, n)); }
            else if (r < 9) s.pop((int)(g() % 90)); else s.size();
        }
        s.pop(4096); s.size();
        run("Fuzz: 250 random operations, small queue, many duplicate scores", s);
    });
    pz::add_test("Scheduler: 400,000 items pushed in 100 batches, interleaved with pops of up to 1,500", 1, [] {
        std::mt19937 g(178); Seq s;
        s.push(rscores(g, 100000), s.take_ids(g, 100000));
        for (int r = 0; r < 100; ++r) {
            VF sc(4000); for (auto& x : sc) x = (float)((int)(g() % 20001) - 10000) / 8.0f;
            s.push(sc, s.take_ids(g, 4000)); s.pop(1500);
            if (r % 10 == 0) s.pop(4096);
        }
        s.size(); s.pop(4096);
        run("Scheduler: 400,000 items pushed in 100 batches, interleaved with pops of up to 1,500", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
