#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct Server).
struct Server;
Server* server_load(const float* h_weights, int n_layers, const int* h_dims);
void server_infer(Server* s, const float* h_batch, int n, float* h_out);
void server_unload(Server* s);

namespace drv {
typedef std::vector<float> VF;
typedef std::vector<int> VI;
struct Net { VI dims; VF w; size_t bytes() const { return w.size() * 4; } int width() const { return *std::max_element(dims.begin(), dims.end()); } };
struct Req { int net; int n; VF x; VI rows; VF exp; };               // `rows`: the batch rows that are checked; exp: their expected outputs
struct Op { char t; int slot = 0; int net = 0; int req = 0; };        // L load net into slot, I infer, U unload

static Net make_net(std::mt19937& g, VI dims) {
    Net n; n.dims = dims;
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (size_t l = 0; l + 1 < dims.size(); ++l) {
        float sc = 1.f / std::sqrt((float)dims[l]);
        for (int i = 0; i < dims[l + 1] * dims[l]; ++i) n.w.push_back(u(g) * sc);
        for (int i = 0; i < dims[l + 1]; ++i) n.w.push_back(u(g) * 0.5f);
    }
    return n;
}

struct Seq {
    std::vector<Net> nets;
    std::vector<Req> reqs;
    std::vector<Op> ops;
    double weights_up = 0, in_bytes = 0, out_bytes = 0, act_bytes = 0, weights_peak = 0, live_w = 0;
    int max_batch = 0, servers = 0, requests = 0;
    std::vector<double> slot_w = std::vector<double>(4, 0.0);
    int add_net(const Net& n) { nets.push_back(n); return (int)nets.size() - 1; }
    void load(int slot, int net) {
        ops.push_back({'L', slot, net, 0}); weights_up += nets[net].bytes(); ++servers;
        live_w += nets[net].bytes() - slot_w[slot]; slot_w[slot] = nets[net].bytes(); weights_peak = std::max(weights_peak, live_w);
    }
    void unload(int slot) { ops.push_back({'U', slot, 0, 0}); live_w -= slot_w[slot]; slot_w[slot] = 0; }
    // rows_mode: 0 = check every row, 1 = first 2 + last 2 rows + every 61st
    void infer(int slot, int net, int n, std::mt19937& g, int rows_mode = 0) {
        Req r; r.net = net; r.n = n;
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        const Net& N = nets[net];
        r.x.resize((size_t)n * N.dims[0]); for (auto& v : r.x) v = u(g);
        for (int i = 0; i < n; ++i) if (rows_mode == 0 || i < 2 || i >= n - 2 || i % 61 == 0) r.rows.push_back(i);
        RefMLP ref(N.w.data(), (int)N.dims.size() - 1, N.dims.data());
        int od = N.dims.back();
        r.exp.resize(r.rows.size() * od);
        for (size_t j = 0; j < r.rows.size(); ++j) ref.infer(&r.x[(size_t)r.rows[j] * N.dims[0]], 1, &r.exp[j * od]);
        reqs.push_back(std::move(r));
        ops.push_back({'I', slot, net, (int)reqs.size() - 1});
        in_bytes += 4.0 * n * N.dims[0]; out_bytes += 4.0 * n * od; max_batch = std::max(max_batch, n); ++requests;
        act_bytes = std::max(act_bytes, 4.0 * n * N.width());
    }
};

static std::string play(const Seq& s, bool check) {
    std::vector<Server*> srv(4, nullptr);
    std::string err;
    size_t maxo = 0;
    for (auto& r : s.reqs) maxo = std::max(maxo, (size_t)r.n * s.nets[r.net].dims.back());
    arena::HostBuf<float> out(maxo + 64, false);
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        if (o.t == 'L') { const Net& N = s.nets[o.net]; srv[o.slot] = server_load(N.w.data(), (int)N.dims.size() - 1, N.dims.data()); }
        else if (o.t == 'U') { server_unload(srv[o.slot]); srv[o.slot] = nullptr; }
        else {
            const Req& r = s.reqs[o.req]; const Net& N = s.nets[r.net]; int od = N.dims.back();
            size_t m = (size_t)r.n * od;
            if (check) for (size_t i = 0; i < m + 64; ++i) out.p[i] = 12345.f;
            server_infer(srv[o.slot], r.x.data(), r.n, out.p);
            if (check && err.empty()) {
                for (size_t j = 0; j < r.rows.size() && err.empty(); ++j)
                    for (int c = 0; c < od; ++c) {
                        float got = out.p[(size_t)r.rows[j] * od + c], e = r.exp[j * od + c];
                        if (!(std::fabs(got - e) <= 1e-4f + 1e-4f * std::fabs(e))) {
                            char b[300];
                            snprintf(b, sizeof b, "op %d (infer, batch of %d): row %d, output %d = %.6g, expected %.6g", step, r.n, r.rows[j], c, got, e);
                            err = b; break;
                        }
                    }
                bool canary = true;
                for (int i = 0; i < 64; ++i) canary &= (out.p[m + i] == 12345.f);
                if (err.empty() && !canary) { char b[200]; snprintf(b, sizeof b, "op %d: server_infer wrote past the end of its n x output array", step); err = b; }
            }
        }
    }
    for (auto* x : srv) if (x) server_unload(x);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("requests", std::to_string(s.requests)); pz::param("layers", std::to_string(s.nets[0].dims.size() - 1));
    if (show) {
        std::string t;
        auto lf = [](const VF& v) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + pz::fmt_num(v[i]); return r + "]"; };
        for (auto& o : s.ops) {
            if (o.t == 'L') { t += "server_load(dims=["; for (size_t i = 0; i < s.nets[o.net].dims.size(); ++i) t += (i ? "," : "") + std::to_string(s.nets[o.net].dims[i]); t += "], weights=" + lf(s.nets[o.net].w) + ")  "; }
            else if (o.t == 'U') t += "server_unload  ";
            else { const Req& r = s.reqs[o.req]; t += "infer(batch=" + lf(r.x) + ") -> " + lf(r.exp) + "  "; }
        }
        pz::info("operations", t);
    }
    double maxw = 0; for (auto& n : s.nets) maxw = std::max(maxw, (double)n.width());
    arena::var("weights_up", s.weights_up); arena::var("weights_peak", s.weights_peak); arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    arena::var("act_bytes", s.act_bytes); arena::var("requests", s.requests); arena::var("servers", s.servers);
    arena::var("lg", std::ceil(std::log2((double)s.max_batch + 1)));
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every inference matched the reference network" : err);
    if (heavy) arena::bench_wall(name, s.weights_up + s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    // Example 1: dims 2 -> 2 -> 1. W0 = [[1,-1],[2,0]], b0 = [0,-1]; W1 = [[1,1]], b1 = [0.5].
    pz::add_test("Example 1", 1, [] {
        std::mt19937 g(1); Seq s;
        Net n; n.dims = {2, 2, 1}; n.w = {1, -1, 2, 0, 0, -1, 1, 1, 0.5f};
        int a = s.add_net(n); s.load(0, a);
        // handcrafted batch: x = (1,2) and (3,1)
        Req r; r.net = a; r.n = 2; r.x = {1, 2, 3, 1}; r.rows = {0, 1}; r.exp = {1.5f, 7.5f};
        s.reqs.push_back(r); s.ops.push_back({'I', 0, a, 0}); s.in_bytes += 16; s.out_bytes += 8; s.max_batch = 2; ++s.requests; s.act_bytes = 4.0 * 2 * 2;
        s.unload(0);
        run("Example 1", s, false, true);
    }, false, true);
    // Example 2: a single linear layer 1 -> 1 (no ReLU on the last layer): y = 2x - 1.
    pz::add_test("Example 2", 1, [] {
        Seq s;
        Net n; n.dims = {1, 1}; n.w = {2, -1};
        int a = s.add_net(n); s.load(0, a);
        Req r; r.net = a; r.n = 2; r.x = {3, -3}; r.rows = {0, 1}; r.exp = {5, -7};
        s.reqs.push_back(r); s.ops.push_back({'I', 0, a, 0});
        Req r2; r2.net = a; r2.n = 1; r2.x = {0.5f}; r2.rows = {0}; r2.exp = {0};
        s.reqs.push_back(r2); s.ops.push_back({'I', 0, a, 1});
        s.in_bytes += 12; s.out_bytes += 12; s.max_batch = 2; s.requests += 2; s.act_bytes = 8;
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Odd shapes 7 -> 13 -> 5 -> 3 (negative outputs, no ReLU after the last layer)", 1, [] {
        std::mt19937 g(41); Seq s; int a = s.add_net(make_net(g, {7, 13, 5, 3})); s.load(0, a);
        for (int n : {1, 2, 5, 16, 17, 40, 1, 33}) s.infer(0, a, n, g);
        s.unload(0);
        run("Odd shapes 7 -> 13 -> 5 -> 3 (negative outputs, no ReLU after the last layer)", s);
    });
    pz::add_test("Dims 5 -> 40 -> 40 -> 40 -> 2 (four layers), batch sizes around the tile size", 1, [] {
        std::mt19937 g(42); Seq s; int a = s.add_net(make_net(g, {5, 40, 40, 40, 2})); s.load(0, a);
        for (int n : {15, 16, 17, 31, 32, 33, 64, 100}) s.infer(0, a, n, g);
        s.unload(0);
        run("Dims 5 -> 40 -> 40 -> 40 -> 2 (four layers), batch sizes around the tile size", s);
    });
    pz::add_test("Batch sizes 1, 2, 3, ... 130, one request each (buffer growth policy)", 1, [] {
        std::mt19937 g(43); Seq s; int a = s.add_net(make_net(g, {20, 64, 64, 10})); s.load(0, a);
        for (int n = 1; n <= 130; ++n) s.infer(0, a, n, g);
        s.unload(0);
        run("Batch sizes 1, 2, 3, ... 130, one request each (buffer growth policy)", s);
    });
    pz::add_test("Two servers loaded at the same time, different networks, interleaved requests", 1, [] {
        std::mt19937 g(44); Seq s;
        int a = s.add_net(make_net(g, {10, 32, 4})), b = s.add_net(make_net(g, {6, 20, 20, 9}));
        s.load(0, a); s.load(1, b);
        for (int i = 0; i < 6; ++i) { s.infer(0, a, 3 + 5 * i, g); s.infer(1, b, 40 - 5 * i, g); }
        s.unload(0); s.infer(1, b, 7, g); s.load(0, b); s.infer(0, b, 9, g); s.infer(1, b, 2, g);          // reload another net into slot 0
        run("Two servers loaded at the same time, different networks, interleaved requests", s);
    });
    pz::add_test("Empty batches, a large batch of 4,096 on a wide network (rows sampled), and reloading", 1, [] {
        std::mt19937 g(45); Seq s;
        int a = s.add_net(make_net(g, {256, 512, 512, 64})); s.load(0, a);
        s.infer(0, a, 0, g); s.infer(0, a, 4096, g, 1); s.infer(0, a, 3, g); s.infer(0, a, 0, g); s.infer(0, a, 1000, g, 1);
        s.unload(0);
        int b = s.add_net(make_net(g, {3, 8, 3})); s.load(0, b); s.infer(0, b, 4, g); s.unload(0);
        run("Empty batches, a large batch of 4,096 on a wide network (rows sampled), and reloading", s);
    });
    pz::add_test("500 requests, batch sizes 1 .. 1,024 (mostly small), network 512 -> 512 -> 512 -> 10", 1, [] {
        std::mt19937 g(46); Seq s; int a = s.add_net(make_net(g, {512, 512, 512, 10})); s.load(0, a);
        for (int i = 0; i < 500; ++i) {
            int r = (int)(g() % 100), n;
            if (r < 70) n = 1 + (int)(g() % 16); else if (r < 95) n = 17 + (int)(g() % 112); else n = 129 + (int)(g() % 896);
            s.infer(0, a, n, g, 1);
        }
        s.unload(0);
        run("500 requests, batch sizes 1 .. 1,024 (mostly small), network 512 -> 512 -> 512 -> 10", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
