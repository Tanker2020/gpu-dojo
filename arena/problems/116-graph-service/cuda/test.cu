#include "harness.cuh"
#include "design.cuh"
#include "reference.h"
#include <map>

// The API under test (the solver defines struct Graph).
struct Graph;
Graph* graph_load(int n, int m, const int* h_row_ptr, const int* h_col_idx);
void graph_bfs_dist(Graph* g, int q, const int* h_src, const int* h_dst, int* h_out);
void graph_khop_count(Graph* g, int q, const int* h_src, int k, int* h_out);
void graph_destroy(Graph* g);

namespace drv {
typedef std::vector<int> VI;
typedef std::pair<int, int> Edge;

struct GDef { RefGraph ref; std::vector<Edge> edges; int m() const { return (int)ref.ci.size(); } };

// Symmetric CSR from an undirected edge list (a self-loop is one entry; duplicates stay duplicates). Adjacency lists are shuffled
// unless `keep_order`.
static GDef make_graph(int n, const std::vector<Edge>& edges, std::mt19937& g, bool keep_order = false) {
    GDef d; d.edges = edges; d.ref.n = n;
    std::vector<VI> adj(n);
    for (auto& e : edges) { adj[e.first].push_back(e.second); if (e.first != e.second) adj[e.second].push_back(e.first); }
    d.ref.rp.assign(n + 1, 0);
    for (int v = 0; v < n; ++v) {
        if (!keep_order) std::shuffle(adj[v].begin(), adj[v].end(), g);
        d.ref.rp[v + 1] = d.ref.rp[v] + (int)adj[v].size();
        d.ref.ci.insert(d.ref.ci.end(), adj[v].begin(), adj[v].end());
    }
    return d;
}

struct Op { char t; int g = 0, k = 0; VI a, b, exp; };      // L load, D destroy, B bfs_dist (a = src, b = dst), K khop (a = src, k)

struct Seq {
    std::vector<GDef> graphs;
    std::vector<Op> ops;
    std::mt19937 gen;
    bool fast = false;
    std::map<std::pair<int, int>, std::vector<int>> cache;       // BFS results per (graph, src)
    int calls = 0, max_q = 1, loads = 0;
    double in_bytes = 0, out_bytes = 0, graph_bytes = 0, live = 0, base_peak = 0, levels = 0;
    std::vector<double> live_of;
    explicit Seq(unsigned seed) : gen(seed) {}
    int add_graph(GDef&& d) { graphs.push_back(std::move(d)); live_of.push_back(0); return (int)graphs.size() - 1; }
    void load(int gi) {
        Op o; o.t = 'L'; o.g = gi; ops.push_back(std::move(o));
        const GDef& d = graphs[gi];
        double gb = 4.0 * (d.ref.n + 1) + 4.0 * d.m();
        graph_bytes += gb; in_bytes += gb; ++loads; ++calls;
        live_of[gi] = gb + 28.0 * d.ref.n; live += live_of[gi]; base_peak = std::max(base_peak, live);
    }
    void destroy(int gi) { Op o; o.t = 'D'; o.g = gi; ops.push_back(std::move(o)); live -= live_of[gi]; live_of[gi] = 0; ++calls; }
    const std::vector<int>& dist(int gi, int src) {
        auto key = std::make_pair(gi, src);
        auto it = cache.find(key);
        if (it == cache.end()) it = cache.emplace(key, graphs[gi].ref.bfs(src)).first;
        return it->second;
    }
    void bfs(int gi, const VI& src, const VI& dst) {
        Op o; o.t = 'B'; o.g = gi; o.a = src; o.b = dst; int q = (int)src.size(); o.exp.resize(q);
        if (!fast) {
            for (int i = 0; i < q; ++i) { const VI& d = dist(gi, src[i]); o.exp[i] = d[dst[i]]; int ecc = graphs[gi].ref.ecc(d); levels += ecc + 1; }
        } else {
            VI depth(64);
            for (int off = 0; off < q; off += 64) {
                int c = std::min(64, q - off);
                graphs[gi].ref.multi(src.data() + off, dst.data() + off, c, -1, o.exp.data() + off, nullptr, depth.data());
                for (int i = 0; i < c; ++i) levels += depth[i] + 1;
            }
        }
        in_bytes += 8.0 * q; out_bytes += 4.0 * q; max_q = std::max(max_q, q); ++calls; ops.push_back(std::move(o));
    }
    void khop(int gi, const VI& src, int k) {
        Op o; o.t = 'K'; o.g = gi; o.a = src; o.k = k; int q = (int)src.size(); o.exp.resize(q);
        if (!fast) {
            for (int i = 0; i < q; ++i) {
                const VI& d = dist(gi, src[i]); int c = 0; for (int x : d) c += (x >= 0 && x <= k); o.exp[i] = c;
                levels += std::min(graphs[gi].ref.ecc(d), k) + 1;
            }
        } else {
            VI depth(64);
            for (int off = 0; off < q; off += 64) {
                int c = std::min(64, q - off);
                graphs[gi].ref.multi(src.data() + off, nullptr, c, k, nullptr, o.exp.data() + off, depth.data());
                for (int i = 0; i < c; ++i) levels += std::min(depth[i], k) + 1;
            }
        }
        in_bytes += 4.0 * q; out_bytes += 4.0 * q; max_q = std::max(max_q, q); ++calls; ops.push_back(std::move(o));
    }
    VI rv(int gi, int q) { VI v(q); for (auto& x : v) x = (int)(gen() % graphs[gi].ref.n); return v; }
};

static std::string play(const Seq& s, bool check) {
    std::vector<Graph*> h(s.graphs.size(), nullptr);
    std::string err;
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        const GDef& d = s.graphs[o.g];
        if (o.t == 'L') h[o.g] = graph_load(d.ref.n, d.m(), d.ref.rp.data(), d.ref.ci.data());
        else if (o.t == 'D') { graph_destroy(h[o.g]); h[o.g] = nullptr; }
        else {
            size_t q = o.a.size();
            VI out(q + 16, 0x5A5A5A5A);
            if (o.t == 'B') graph_bfs_dist(h[o.g], (int)q, o.a.data(), o.b.data(), out.data());
            else graph_khop_count(h[o.g], (int)q, o.a.data(), o.k, out.data());
            if (check && err.empty()) {
                for (size_t i = 0; i < q && err.empty(); ++i)
                    if (out[i] != o.exp[i]) {
                        char b[300];
                        if (o.t == 'B') snprintf(b, sizeof b, "op %d (graph_bfs_dist, %zu queries): query %zu (src %d, dst %d): got %d, expected %d", step, q, i, o.a[i], o.b[i], out[i], o.exp[i]);
                        else snprintf(b, sizeof b, "op %d (graph_khop_count, k = %d, %zu queries): query %zu (src %d): got %d, expected %d", step, o.k, q, i, o.a[i], out[i], o.exp[i]);
                        err = b;
                    }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (out[q + i] == 0x5A5A5A5A);
                if (err.empty() && !canary) err = "op " + std::to_string(step) + ": results written past the end of the q-element output array";
            }
        }
    }
    for (auto* p : h) if (p) graph_destroy(p);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("graphs loaded", std::to_string(s.loads)); pz::param("calls", std::to_string(s.calls));
    if (show) {
        std::string t;
        for (auto& o : s.ops) {
            auto list = [](const VI& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]); return r + "]"; };
            if (o.t == 'L') {
                const GDef& d = s.graphs[o.g];
                t += "graph_load(n=" + std::to_string(d.ref.n) + ", undirected edges: ";
                for (size_t i = 0; i < d.edges.size(); ++i) t += (i ? ", " : "") + std::to_string(d.edges[i].first) + "-" + std::to_string(d.edges[i].second);
                t += ")  ";
            } else if (o.t == 'D') t += "graph_destroy  ";
            else if (o.t == 'B') t += "bfs_dist(src=" + list(o.a) + ", dst=" + list(o.b) + ") -> " + list(o.exp) + "  ";
            else t += "khop_count(src=" + list(o.a) + ", k=" + std::to_string(o.k) + ") -> " + list(o.exp) + "  ";
        }
        pz::info("operations", t);
    }
    arena::var("graph_bytes", s.graph_bytes); arena::var("base_bytes", s.base_peak); arena::var("max_q", s.max_q);
    arena::var("graphs", s.loads); arena::var("calls", s.calls + 2); arena::var("levels", s.levels);
    arena::var("lg", std::ceil(std::log2((double)s.max_q + 1))); arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every distance and count matched the reference" : err);
    if (heavy) arena::bench_wall(name, s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}

static std::vector<Edge> random_edges(std::mt19937& g, int n, int m) {
    std::vector<Edge> e; e.reserve(m);
    for (int i = 0; i < m; ++i) e.push_back({(int)(g() % n), (int)(g() % n)});
    return e;
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        std::mt19937 g(1); Seq s(1);
        int gi = s.add_graph(make_graph(6, {{0, 1}, {0, 1}, {1, 2}, {2, 3}, {2, 2}, {4, 5}}, g, true));
        s.load(gi);
        s.bfs(gi, {0, 0, 0, 4}, {3, 0, 5, 5});
        s.khop(gi, {0, 2, 4, 5}, 1);
        s.khop(gi, {0, 3}, 2);
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        std::mt19937 g(2); Seq s(2);
        int gi = s.add_graph(make_graph(5, {{0, 1}, {1, 2}, {2, 3}, {3, 0}}, g, true));
        s.load(gi);
        s.bfs(gi, {0, 1, 0, 4}, {2, 3, 4, 4});
        s.khop(gi, {0, 4}, 0); s.khop(gi, {0, 4}, 1); s.khop(gi, {0, 4}, 10);
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("A path of 5,000 vertices (5,000 BFS levels), queries from both ends", 1, [] {
        std::mt19937 g(3); Seq s(3);
        std::vector<Edge> e; for (int i = 0; i + 1 < 5000; ++i) e.push_back({i, i + 1});
        int gi = s.add_graph(make_graph(5000, e, g));
        s.load(gi);
        s.bfs(gi, {0, 4999, 0, 2500, 17, 4999}, {4999, 0, 1, 2400, 17, 4998});
        s.khop(gi, {0, 2500, 4999}, 3000); s.khop(gi, {10, 4990}, 25); s.khop(gi, {1234}, 100000);
        run("A path of 5,000 vertices (5,000 BFS levels), queries from both ends", s);
    });
    pz::add_test("A star with 3,000 leaves (one huge adjacency list), plus a grid", 1, [] {
        std::mt19937 g(4); Seq s(4);
        std::vector<Edge> e; for (int i = 1; i < 3000; ++i) e.push_back({0, i});
        int gi = s.add_graph(make_graph(3000, e, g));
        std::vector<Edge> e2; int W = 60, H = 40;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { if (x + 1 < W) e2.push_back({y * W + x, y * W + x + 1}); if (y + 1 < H) e2.push_back({y * W + x, (y + 1) * W + x}); }
        int gj = s.add_graph(make_graph(W * H, e2, g));
        s.load(gi);
        s.bfs(gi, {5, 5, 0, 1, 2999}, {6, 0, 2999, 2998, 2999}); s.khop(gi, {0, 1, 2999}, 1); s.khop(gi, {0, 1}, 2);
        s.load(gj);
        s.bfs(gj, {0, 0, 59, 1000}, {W * H - 1, 59, 2340, 1000}); s.khop(gj, {0, 1230, W * H - 1}, 10); s.khop(gj, {0}, 200);
        s.destroy(gi);
        run("A star with 3,000 leaves (one huge adjacency list), plus a grid", s);
    });
    pz::add_test("Components, isolated vertices, self-loops, duplicate edges, unreachable targets", 1, [] {
        std::mt19937 g(5); Seq s(5);
        std::vector<Edge> e;
        for (int i = 0; i < 300; ++i) e.push_back({i, (i + 1) % 300});              // a cycle of 300
        for (int i = 300; i < 340; ++i) { e.push_back({i, i}); e.push_back({i, i + 1}); e.push_back({i, i + 1}); }   // a path with loops and doubled edges
        for (int i = 0; i < 60; ++i) e.push_back({17, 17});
        int gi = s.add_graph(make_graph(400, e, g));    // 342..399 isolated
        s.load(gi);
        VI src, dst;
        for (int i = 0; i < 80; ++i) { src.push_back((int)(g() % 400)); dst.push_back((int)(g() % 400)); }
        src.push_back(350); dst.push_back(350); src.push_back(0); dst.push_back(350); src.push_back(341); dst.push_back(300);
        s.bfs(gi, src, dst);
        s.khop(gi, {0, 17, 300, 341, 350, 399}, 0); s.khop(gi, {0, 17, 300, 341, 350, 399}, 3); s.khop(gi, {0, 17, 300, 341, 350, 399}, 1000000000);
        run("Components, isolated vertices, self-loops, duplicate edges, unreachable targets", s);
    });
    pz::add_test("Batch sizes 1, 2, 63, 64, 65, 127, 128, 129, 200 (query 63 and 64 share a word boundary)", 1, [] {
        std::mt19937 g(6); Seq s(6);
        int gi = s.add_graph(make_graph(2000, random_edges(g, 2000, 3000), g));
        s.load(gi);
        for (int q : {1, 2, 63, 64, 65, 127, 128, 129, 200}) { s.bfs(gi, s.rv(gi, q), s.rv(gi, q)); s.khop(gi, s.rv(gi, q), 2 + q % 3); }
        run("Batch sizes 1, 2, 63, 64, 65, 127, 128, 129, 200 (query 63 and 64 share a word boundary)", s);
    });
    pz::add_test("The same source many times in one batch, and sources equal to targets", 1, [] {
        std::mt19937 g(7); Seq s(7);
        int gi = s.add_graph(make_graph(1500, random_edges(g, 1500, 2200), g));
        s.load(gi);
        VI src(150, 77), dst = s.rv(gi, 150); for (int i = 0; i < 150; i += 5) dst[i] = 77;
        s.bfs(gi, src, dst);
        VI a = s.rv(gi, 70); VI b = a; for (int i = 0; i < 70; i += 2) b[i] = (int)(g() % 1500);
        s.bfs(gi, a, b); s.khop(gi, src, 3); s.khop(gi, a, 0);
        run("The same source many times in one batch, and sources equal to targets", s);
    });
    pz::add_test("Scratch must be reset: 40 mixed batches on the same graph, with a reload in the middle", 1, [] {
        std::mt19937 g(8); Seq s(8);
        int gi = s.add_graph(make_graph(3000, random_edges(g, 3000, 3600), g));
        s.load(gi);
        for (int r = 0; r < 20; ++r) {
            int q = 1 + (int)(g() % 90);
            s.bfs(gi, s.rv(gi, q), s.rv(gi, q)); s.khop(gi, s.rv(gi, 1 + (int)(g() % 90)), (int)(g() % 12));
        }
        s.destroy(gi); s.load(gi);
        for (int r = 0; r < 10; ++r) { int q = 1 + (int)(g() % 90); s.bfs(gi, s.rv(gi, q), s.rv(gi, q)); s.khop(gi, s.rv(gi, q), (int)(g() % 12)); }
        run("Scratch must be reset: 40 mixed batches on the same graph, with a reload in the middle", s);
    });
    pz::add_test("Two graphs alive at the same time, queries interleaved, one destroyed and reloaded", 1, [] {
        std::mt19937 g(9); Seq s(9);
        int a = s.add_graph(make_graph(1200, random_edges(g, 1200, 1800), g));
        int b = s.add_graph(make_graph(777, random_edges(g, 777, 700), g));
        s.load(a); s.load(b);
        for (int r = 0; r < 6; ++r) { s.bfs(a, s.rv(a, 70), s.rv(a, 70)); s.khop(b, s.rv(b, 70), 4); s.bfs(b, s.rv(b, 30), s.rv(b, 30)); s.khop(a, s.rv(a, 30), 3); }
        s.destroy(a); s.load(a);
        s.bfs(b, s.rv(b, 10), s.rv(b, 10)); s.bfs(a, s.rv(a, 100), s.rv(a, 100));
        run("Two graphs alive at the same time, queries interleaved, one destroyed and reloaded", s);
    });
    pz::add_test("Fuzz: tiny graphs (n from 1 to 12), every vertex pair", 1, [] {
        std::mt19937 g(10); Seq s(10);
        for (int n = 1; n <= 12; ++n) {
            int gi = s.add_graph(make_graph(n, random_edges(g, n, n + (int)(g() % 6)), g));
            s.load(gi);
            VI a, b; for (int u = 0; u < n; ++u) for (int v = 0; v < n; ++v) { a.push_back(u); b.push_back(v); }
            s.bfs(gi, a, b);
            VI sv; for (int u = 0; u < n; ++u) sv.push_back(u);
            for (int k : {0, 1, 2, 5}) s.khop(gi, sv, k);
            s.destroy(gi);
        }
        run("Fuzz: tiny graphs (n from 1 to 12), every vertex pair", s);
    });
    pz::add_test("Social graph: 300,000 vertices, 1.8 million edges, 1,152 queries", 1, [] {
        std::mt19937 g(11); Seq s(11); s.fast = true;
        GDef d = make_graph(300000, random_edges(g, 300000, 1800000), g);
        int gi = s.add_graph(std::move(d));
        // sanity: the reference's 64-way search must agree with plain BFS on a sample (outside the timed region)
        { VI a = s.rv(gi, 6), b = s.rv(gi, 6), dd(6), cc(6), dp(6);
          s.graphs[gi].ref.multi(a.data(), b.data(), 6, -1, dd.data(), nullptr, dp.data());
          s.graphs[gi].ref.multi(a.data(), nullptr, 6, 3, nullptr, cc.data(), nullptr);
          for (int i = 0; i < 6; ++i) { VI pl = s.graphs[gi].ref.bfs(a[i]); int c3 = 0; for (int x : pl) c3 += (x >= 0 && x <= 3);
            if (dd[i] != pl[b[i]] || cc[i] != c3 || dp[i] != s.graphs[gi].ref.ecc(pl)) throw pz::Failure("internal: reference multi-source BFS disagrees with plain BFS", false); } }
        s.load(gi);
        for (int r = 0; r < 4; ++r) s.bfs(gi, s.rv(gi, 192), s.rv(gi, 192));
        for (int r = 0; r < 4; ++r) s.khop(gi, s.rv(gi, 96), 2 + r % 2);
        run("Social graph: 300,000 vertices, 1.8 million edges, 1,152 queries", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
