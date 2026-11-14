#include "harness.cuh"
#include "design.cuh"
#include "reference.h"
#include <set>

// The API under test (the solver defines struct Index).
struct Index;
Index* index_create(int dim);
void index_add(Index* x, const float* h_vecs, const int* h_ids, int n);
void index_remove(Index* x, const int* h_ids, int n);
int index_size(Index* x);
void index_search(Index* x, const float* h_queries, int q, int k, int* h_out_ids, float* h_out_scores);
void index_destroy(Index* x);

namespace drv {
typedef std::vector<float> VF;
typedef std::vector<int> VI;
struct Op { char t; VF vecs; VI ids; int q = 0, k = 0; VI eids; VF escores; int esize = 0; };   // A add, R remove, S search, Z size

struct Seq {
    int dim;
    std::vector<Op> ops;
    RefIndex ref;
    int peak_live = 0, calls = 0;
    double payload = 0, results = 0, batch_bytes = 0;
    explicit Seq(int d) : dim(d), ref(d) {}
    void add(const VF& v, const VI& ids) {
        Op o; o.t = 'A'; o.vecs = v; o.ids = ids; ref.add(v.data(), ids.data(), (int)ids.size());
        payload += (4.0 * dim + 4) * ids.size(); batch_bytes = std::max(batch_bytes, 4.0 * dim * ids.size()); ++calls;
        ops.push_back(std::move(o)); peak_live = std::max(peak_live, ref.size());
    }
    void remove(const VI& ids) { Op o; o.t = 'R'; o.ids = ids; ref.remove(ids.data(), (int)ids.size()); payload += 4.0 * ids.size(); ++calls; ops.push_back(std::move(o)); }
    void size() { Op o; o.t = 'Z'; o.esize = ref.size(); results += 4; ++calls; ops.push_back(std::move(o)); }
    void search(const VF& qs, int k) {
        Op o; o.t = 'S'; o.vecs = qs; o.q = (int)(qs.size() / dim); o.k = k;
        o.eids.resize((size_t)o.q * k); o.escores.resize((size_t)o.q * k);
        ref.search(qs.data(), o.q, k, o.eids.data(), o.escores.data());
        payload += 4.0 * qs.size(); results += 8.0 * o.q * k; batch_bytes = std::max(batch_bytes, 4.0 * qs.size()); ++calls; ops.push_back(std::move(o));
    }
};

static std::string play(const Seq& s, bool check) {
    Index* x = index_create(s.dim);
    std::string err;
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        if (o.t == 'A') index_add(x, o.vecs.data(), o.ids.data(), (int)o.ids.size());
        else if (o.t == 'R') index_remove(x, o.ids.data(), (int)o.ids.size());
        else if (o.t == 'Z') {
            int z = index_size(x);
            if (check && err.empty() && z != o.esize) { char b[160]; snprintf(b, sizeof b, "op %d: index_size() = %d, expected %d", step, z, o.esize); err = b; }
        } else {
            size_t m = (size_t)o.q * o.k;
            VI gi(m + 16, 0x7F7F7F7F); VF gs(m + 16, 3.0e38f);
            index_search(x, o.vecs.data(), o.q, o.k, gi.data(), gs.data());
            if (check && err.empty()) {
                for (size_t i = 0; i < m && err.empty(); ++i)
                    if (gi[i] != o.eids[i] || gs[i] != o.escores[i]) {
                        char b[300];
                        snprintf(b, sizeof b, "op %d (search q=%d, k=%d): query %zu, rank %zu: got id %d score %g, expected id %d score %g%s", step, o.q, o.k,
                                 i / o.k, i % o.k, gi[i], gs[i], o.eids[i], o.escores[i],
                                 (gs[i] == o.escores[i] ? "  (equal scores: the LOWER id must come first)" : ""));
                        err = b;
                    }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (gi[m + i] == 0x7F7F7F7F && gs[m + i] == 3.0e38f);
                if (err.empty() && !canary) { char b[200]; snprintf(b, sizeof b, "op %d: index_search wrote past the end of its q*k output arrays", step); err = b; }
            }
        }
    }
    index_destroy(x);
    return err;
}

static void run(const std::string& name, const std::vector<Seq>& seqs, bool heavy = false, bool show = false) {
    double payload = 0, results = 0, batch = 0, vec_bytes = 0; int calls = 0, peak = 0, maxq = 0;
    for (auto& s : seqs) {
        payload += s.payload; results += s.results; batch = std::max(batch, s.batch_bytes); calls += s.calls; peak = std::max(peak, s.peak_live);
        vec_bytes = std::max(vec_bytes, 4.0 * s.dim * s.peak_live);
        for (auto& o : s.ops) if (o.t == 'S') maxq = std::max(maxq, o.q);
    }
    pz::param("dim", std::to_string(seqs[0].dim)); pz::param("calls", std::to_string(calls));
    if (show) {
        std::string t = "index_create(dim=" + std::to_string(seqs[0].dim) + ")  ";
        auto li = [](const VI& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]); return r + "]"; };
        auto lf = [](const VF& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + pz::fmt_num(v[i]); return r + "]"; };
        for (auto& o : seqs[0].ops) {
            if (o.t == 'A') t += "add(vectors=" + lf(o.vecs) + ", ids=" + li(o.ids) + ")  ";
            else if (o.t == 'R') t += "remove(" + li(o.ids) + ")  ";
            else if (o.t == 'Z') t += "size() -> " + std::to_string(o.esize) + "  ";
            else t += "search(queries=" + lf(o.vecs) + ", k=" + std::to_string(o.k) + ") -> ids " + li(o.eids) + " scores " + lf(o.escores) + "  ";
        }
        pz::info("operations", t);
    }
    arena::var("peak_live", peak); arena::var("vec_bytes", vec_bytes); arena::var("batch_bytes", batch);
    arena::var("payload_bytes", payload); arena::var("result_bytes", results); arena::var("calls", calls + 2 * (int)seqs.size());
    arena::var("lg", std::ceil(std::log2((double)peak + maxq + 2)));
    std::string err;
    arena::tracked(name, [&] { for (auto& s : seqs) { err = play(s, true); if (!err.empty()) break; } });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every search returned exactly the reference ids and scores" : err);
    if (heavy) arena::bench_wall(name, payload + results, 0, [&] { for (auto& s : seqs) play(s, false); }, 5);
}

static VF rvec(std::mt19937& g, size_t n, int lo, int hi) { VF v(n); for (auto& x : v) x = (float)(lo + (int)(g() % (unsigned)(hi - lo + 1))); return v; }
static VI rids(std::mt19937& g, size_t n, std::set<int>& used, int range = 1000000) {   // distinct ids, not used before, unsorted
    VI v;
    while (v.size() < n) { int id = (int)(g() % range); if (used.insert(id).second) v.push_back(id); }
    return v;
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    // Example 1: dim 2. Vectors (1,0), (0,1), (1,1) with ids 10, 20, 30.
    pz::add_test("Example 1", 1, [] {
        Seq s(2);
        s.add({1, 0, 0, 1, 1, 1}, {10, 20, 30});
        s.search({1, 1}, 2); s.remove({30}); s.search({1, 1}, 2); s.size();
        run("Example 1", {s}, false, true);
    }, false, true);
    // Example 2: dim 1, k larger than the number of vectors, replace, remove an absent id.
    pz::add_test("Example 2", 1, [] {
        Seq s(1);
        s.add({3}, {5}); s.search({2}, 3); s.add({-1}, {5}); s.search({2}, 1); s.remove({5, 99}); s.size(); s.search({2}, 1);
        run("Example 2", {s}, false, true);
    }, false, true);
    pz::add_test("Ties everywhere: components in {-1, 0, 1}, dimension 3, k = 32", 1, [] {
        std::mt19937 g(31); std::set<int> used; Seq s(3);
        s.add(rvec(g, 3 * 800, -1, 1), rids(g, 800, used)); s.search(rvec(g, 3 * 50, -1, 1), 32);
        s.search(rvec(g, 3 * 5, 0, 0), 32);                        // zero queries: every score is 0, the 32 lowest ids win
        run("Ties everywhere: components in {-1, 0, 1}, dimension 3, k = 32", {s});
    });
    pz::add_test("Fewer vectors than k, then remove everything", 1, [] {
        std::mt19937 g(32); std::set<int> used; Seq s(8);
        VI ids = rids(g, 10, used);
        s.search(rvec(g, 8 * 3, -3, 3), 5);                         // empty index
        s.add(rvec(g, 8 * 10, -3, 3), ids); s.search(rvec(g, 8 * 4, -3, 3), 32);
        s.remove(ids); s.size(); s.search(rvec(g, 8 * 4, -3, 3), 32);
        s.add(rvec(g, 8 * 2, -3, 3), {1, 2}); s.search(rvec(g, 8 * 2, -3, 3), 3);
        run("Fewer vectors than k, then remove everything", {s});
    });
    pz::add_test("Removed ids never appear; re-added ids use their new vectors", 1, [] {
        std::mt19937 g(33); std::set<int> used; Seq s(16);
        VI ids = rids(g, 1200, used);
        s.add(rvec(g, 16 * 1200, -4, 4), ids); s.search(rvec(g, 16 * 40, -4, 4), 20);
        VI gone(ids.begin(), ids.begin() + 400); s.remove(gone); s.remove(gone); s.size();
        s.search(rvec(g, 16 * 40, -4, 4), 20);
        VI back(gone.begin(), gone.begin() + 120); for (int i = 0; i < 20; ++i) back.push_back(2000000 + i);    // 120 old ids, 20 new ones
        s.add(rvec(g, 16 * back.size(), -4, 4), back); s.search(rvec(g, 16 * 40, -4, 4), 20); s.size();
        run("Removed ids never appear; re-added ids use their new vectors", {s});
    });
    pz::add_test("Replacing existing ids with new vectors", 1, [] {
        std::mt19937 g(34); std::set<int> used; Seq s(12);
        VI ids = rids(g, 500, used);
        s.add(rvec(g, 12 * 500, -4, 4), ids); s.search(rvec(g, 12 * 20, -4, 4), 10);
        VI again(ids.begin(), ids.begin() + 250); for (int i = 0; i < 50; ++i) again.push_back(3000000 + i);
        s.add(rvec(g, 12 * again.size(), -4, 4), again); s.size(); s.search(rvec(g, 12 * 20, -4, 4), 10);
        run("Replacing existing ids with new vectors", {s});
    });
    pz::add_test("Dimensions 1, 7, 33, 100 and 128", 1, [] {
        std::mt19937 g(35); std::vector<Seq> v;
        for (int dim : {1, 7, 33, 100, 128}) {
            Seq s(dim); std::set<int> used; VI ids = rids(g, 500, used);
            s.add(rvec(g, (size_t)dim * 500, -4, 4), ids); s.search(rvec(g, (size_t)dim * 33, -4, 4), 7);
            VI rm(ids.begin(), ids.begin() + 150); s.remove(rm); s.search(rvec(g, (size_t)dim * 33, -4, 4), 16);
            v.push_back(std::move(s));
        }
        run("Dimensions 1, 7, 33, 100 and 128", v);
    });
    pz::add_test("Churn: 100 rounds of removing 250 and adding 250 (freed memory must be reused)", 1, [] {
        std::mt19937 g(36); std::set<int> used; Seq s(32);
        std::vector<VI> gen;
        gen.push_back(rids(g, 1000, used)); s.add(rvec(g, 32 * 1000, -4, 4), gen[0]);
        VI live = gen[0];
        for (int r = 1; r <= 100; ++r) {
            VI rm(live.begin(), live.begin() + 250); live.erase(live.begin(), live.begin() + 250);
            s.remove(rm);
            VI nw = rids(g, 250, used); live.insert(live.end(), nw.begin(), nw.end());
            s.add(rvec(g, 32 * 250, -4, 4), nw);
            if (r % 25 == 0) { s.search(rvec(g, 32 * 8, -4, 4), 10); s.size(); }
        }
        run("Churn: 100 rounds of removing 250 and adding 250 (freed memory must be reused)", {s});
    });
    pz::add_test("3,000 vectors of dimension 32 and six searches between small updates (no re-uploads)", 1, [] {
        std::mt19937 g(37); std::set<int> used; Seq s(32);
        VI ids = rids(g, 3000, used);
        s.add(rvec(g, 32 * 3000, -4, 4), ids);
        for (int r = 0; r < 6; ++r) {
            s.search(rvec(g, 32 * 16, -4, 4), 10);
            VI nw = rids(g, 20, used); s.add(rvec(g, 32 * 20, -4, 4), nw);
            VI rm(ids.begin() + r * 10, ids.begin() + r * 10 + 10); s.remove(rm);
        }
        run("3,000 vectors of dimension 32 and six searches between small updates (no re-uploads)", {s});
    });
    pz::add_test("105,000 vectors of dimension 64, 48 queries per search, adds, removes and replacements", 1, [] {
        std::mt19937 g(38); std::set<int> used; Seq s(64);
        VI all;
        for (int b = 0; b < 3; ++b) {
            VI ids = rids(g, 35000, used); all.insert(all.end(), ids.begin(), ids.end());
            s.add(rvec(g, 64 * 35000, -4, 4), ids); s.search(rvec(g, 64 * 48, -4, 4), 10);
        }
        VI rm; for (int i = 0; i < 15000; ++i) rm.push_back(all[i * 7]);
        s.remove(rm); s.search(rvec(g, 64 * 48, -4, 4), 10);
        VI nw = rids(g, 10000, used); nw.insert(nw.end(), all.begin() + 1, all.begin() + 5001);      // 10,000 new ids + 5,000 old ones (replaced or re-added)
        s.add(rvec(g, 64 * 15000, -4, 4), nw); s.search(rvec(g, 64 * 48, -4, 4), 10); s.size();
        run("105,000 vectors of dimension 64, 48 queries per search, adds, removes and replacements", {s}, true);
    }, true);
    return pz::run_all(argc, argv);
}
