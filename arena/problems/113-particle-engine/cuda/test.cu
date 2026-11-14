#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct Sim).
struct Sim;
Sim* sim_create(int n, float gx, float gy, float gz, float drag, float spring);
void sim_set_state(Sim* s, const float* h_pos, const float* h_vel);
void sim_step(Sim* s, float dt, int steps);
void sim_get_positions(Sim* s, float* h_pos);
void sim_destroy(Sim* s);

namespace drv {
typedef std::vector<float> VF;
struct SimSpec { int n; float g[3], drag, spring; };
struct Op { char t; int sim = 0; float dt = 0; int steps = 0; int state = -1; VF exp; };   // S set_state, T step, G get_positions

static uint32_t hsh(uint64_t x) {
    x = x * 0x9E3779B97F4A7C15ull + 0x1234567ull; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return (uint32_t)x;
}
// deterministic initial state: positions in [-10, 10), velocities in [-3, 3)
static void make_state(int n, int seed, VF& pos, VF& vel) {
    pos.resize((size_t)n * 3); vel.resize((size_t)n * 3);
    for (size_t i = 0; i < pos.size(); ++i) {
        pos[i] = (float)(hsh(i * 2 + (uint64_t)seed * 1000003ull) >> 8) / 16777216.f * 20.f - 10.f;
        vel[i] = (float)(hsh(i * 2 + 1 + (uint64_t)seed * 1000003ull) >> 8) / 16777216.f * 6.f - 3.f;
    }
}
// which particles the reference simulates (all for small n; a spread-out sample for huge n: particles are independent)
static std::vector<int> sample(int n) {
    std::vector<int> sel;
    if (n <= 100000) { for (int i = 0; i < n; ++i) sel.push_back(i); return sel; }
    for (int i = 0; i < 20000; ++i) { sel.push_back(i); sel.push_back(n - 1 - i); }
    for (int i = 20000; i < n - 20000; i += 127) sel.push_back(i);
    std::sort(sel.begin(), sel.end());
    return sel;
}

struct Seq {
    std::vector<SimSpec> sims;
    std::vector<Op> ops;
    struct State { int seed; VF lp, lv; };                           // generated from the seed, or literal if lp is non-empty
    std::vector<State> states;
    std::vector<RefSim> ref;
    std::vector<std::vector<int>> sel;
    std::vector<VF> hp, hv;                                        // full generated states (kept for the test run)
    double up = 0, down = 0, sum_n = 0; int sets = 0, gets = 0, steps_calls = 0;
    int add_sim(int n, float gx, float gy, float gz, float drag, float spring) {
        sims.push_back({n, {gx, gy, gz}, drag, spring}); ref.emplace_back(gx, gy, gz, drag, spring); sel.push_back(sample(n)); sum_n += n;
        VF z(3 * sel.back().size(), 0.f); ref.back().set_state(z.data(), z.data(), sel.back().size());     // at rest at the origin
        return (int)sims.size() - 1;
    }
    static void state_of(int n, const State& st, VF& p, VF& v) { if (!st.lp.empty()) { p = st.lp; v = st.lv; } else make_state(n, st.seed, p, v); }
    void set_state(int sim, int seed, VF lp = {}, VF lv = {}) {
        Op o; o.t = 'S'; o.sim = sim; o.state = (int)states.size(); states.push_back({seed, lp, lv});
        VF p, v; state_of(sims[sim].n, states.back(), p, v);
        VF sp, sv; for (int i : sel[sim]) for (int a = 0; a < 3; ++a) { sp.push_back(p[3 * (size_t)i + a]); sv.push_back(v[3 * (size_t)i + a]); }
        ref[sim].set_state(sp.data(), sv.data(), sel[sim].size());
        up += 24.0 * sims[sim].n; ++sets; ops.push_back(std::move(o));
    }
    void step(int sim, float dt, int steps) { Op o; o.t = 'T'; o.sim = sim; o.dt = dt; o.steps = steps; ref[sim].step(dt, steps); ++steps_calls; ops.push_back(std::move(o)); }
    void get(int sim) { Op o; o.t = 'G'; o.sim = sim; o.exp = ref[sim].pos; down += 12.0 * sims[sim].n; ++gets; ops.push_back(std::move(o)); }
};

struct Cache { std::vector<VF> p, v; arena::HostBuf<float>* out; };
static std::string play(const Seq& s, const Cache& cache, bool check) {
    std::vector<Sim*> sim;
    for (auto& sp : s.sims) sim.push_back(sim_create(sp.n, sp.g[0], sp.g[1], sp.g[2], sp.drag, sp.spring));
    std::string err;
    size_t maxn = 0; for (auto& sp : s.sims) maxn = std::max<size_t>(maxn, sp.n);
    arena::HostBuf<float>& out = *cache.out;         // pageable host memory handed to the solver (not counted by the tracker)
    int step = 0;
    for (auto& o : s.ops) {
        ++step;
        const SimSpec& sp = s.sims[o.sim];
        if (o.t == 'S') {
            sim_set_state(sim[o.sim], cache.p[o.state].data(), cache.v[o.state].data());
        } else if (o.t == 'T') sim_step(sim[o.sim], o.dt, o.steps);
        else {
            size_t m = (size_t)sp.n * 3;
            if (check) for (size_t i = 0; i < m + 64; ++i) out.p[i] = 12345.f;
            sim_get_positions(sim[o.sim], out.p);
            if (check && err.empty()) {
                const auto& sel = s.sel[o.sim];
                for (size_t j = 0; j < sel.size() && err.empty(); ++j)
                    for (int a = 0; a < 3; ++a) {
                        float got = out.p[3 * (size_t)sel[j] + a], e = o.exp[3 * j + a];
                        if (!(std::fabs(got - e) <= 1e-3f + 1e-4f * std::fabs(e))) {   // also catches NaN
                            char b[300];
                            snprintf(b, sizeof b, "op %d (get_positions of sim %d): particle %d, %c = %.6g, expected %.6g", step, o.sim, sel[j], "xyz"[a], got, e);
                            err = b; break;
                        }
                    }
                bool canary = true;
                for (int i = 0; i < 64; ++i) canary &= (out.p[m + i] == 12345.f);
                if (err.empty() && !canary) { char b[200]; snprintf(b, sizeof b, "op %d: sim_get_positions wrote past the end of its n*3 output array", step); err = b; }
            }
        }
    }
    pz::sync("simulation");
    for (auto* x : sim) sim_destroy(x);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("particles", std::to_string(s.sims[0].n)); pz::param("operations", std::to_string(s.ops.size()));
    if (show) {
        std::string t;
        auto f = [](float x) { return pz::fmt_num(x); };
        for (size_t i = 0; i < s.sims.size(); ++i)
            t += "sim_create(n=" + std::to_string(s.sims[i].n) + ", g=(" + f(s.sims[i].g[0]) + "," + f(s.sims[i].g[1]) + "," + f(s.sims[i].g[2]) + "), drag=" + f(s.sims[i].drag) + ", spring=" + f(s.sims[i].spring) + ")  ";
        for (auto& o : s.ops) {
            if (o.t == 'S') {
                const auto& st = s.states[o.state];
                if (st.lp.empty()) t += "set_state(<generated state>)  ";
                else {
                    t += "set_state(pos=["; for (size_t i = 0; i < st.lp.size(); ++i) t += (i ? "," : "") + f(st.lp[i]);
                    t += "], vel=["; for (size_t i = 0; i < st.lv.size(); ++i) t += (i ? "," : "") + f(st.lv[i]); t += "])  ";
                }
            } else if (o.t == 'T') t += "step(dt=" + f(o.dt) + ", steps=" + std::to_string(o.steps) + ")  ";
            else { t += "get_positions() -> ["; for (size_t i = 0; i < o.exp.size(); ++i) t += (i ? "," : "") + f(o.exp[i]); t += "]  "; }
        }
        pz::info("operations", t);
    }
    arena::var("sum_n", s.sum_n); arena::var("up_bytes", s.up); arena::var("down_bytes", s.down);
    arena::var("sims", (double)s.sims.size()); arena::var("calls", (double)s.ops.size());
    Cache cache; size_t maxn = 0;
    for (auto& sp : s.sims) maxn = std::max<size_t>(maxn, sp.n);
    arena::HostBuf<float> out(maxn * 3 + 64, false);
    cache.out = &out; cache.p.resize(s.states.size()); cache.v.resize(s.states.size());
    for (size_t i = 0; i < s.states.size(); ++i) { int n = 0; for (auto& o : s.ops) if (o.t == 'S' && o.state == (int)i) n = s.sims[o.sim].n; Seq::state_of(n, s.states[i], cache.p[i], cache.v[i]); }
    std::string err;
    arena::tracked(name, [&] { err = play(s, cache, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every get_positions matched the reference simulation" : err);
    if (heavy) arena::bench_wall(name, s.up + s.down, 0, [&] { play(s, cache, false); }, 5);
}
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    // Example 1: two particles. Gravity (0,-8,0), drag 0.5, no spring; dt = 0.25.
    pz::add_test("Example 1", 1, [] {
        Seq s; int a = s.add_sim(2, 0.f, -8.f, 0.f, 0.5f, 0.f);
        s.set_state(a, 0, {0, 10, 0, 1, 0, -1}, {1, 0, 0, 0, 2, 0});     // p0 = (0,10,0), v0 = (1,0,0); p1 = (1,0,-1), v1 = (0,2,0)
        s.step(a, 0.25f, 2); s.get(a);
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s; int a = s.add_sim(1, 0.f, 0.f, 0.f, 0.f, 1.f);
        s.get(a);                                                     // before set_state: at rest at the origin
        s.step(a, 0.5f, 3); s.get(a);                                 // nothing happens: no force acts on a particle at rest at the origin
        s.set_state(a, 1, {2, 0, 0}, {0, 0, 0}); s.step(a, 0.5f, 1); s.get(a); s.get(a);   // a=-2 -> v=-1 -> p=1.5
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Particle counts 1, 31, 257, 1,000 (not multiples of the block size)", 1, [] {
        Seq s;
        int k = 0;
        for (int n : {1, 31, 257, 1000}) {
            int a = s.add_sim(n, 0.5f, -9.75f, 0.25f, 0.4f, 0.5f);
            s.set_state(a, 10 + k++); s.step(a, 0.0625f, 25); s.get(a); s.step(a, 0.125f, 10); s.get(a);
        }
        run("Particle counts 1, 31, 257, 1,000 (not multiples of the block size)", s);
    });
    pz::add_test("Odd and even step counts, steps = 0, and repeated reads", 1, [] {
        Seq s; int a = s.add_sim(5000, 0.f, -9.75f, 0.f, 0.3f, 1.f);
        s.set_state(a, 3);
        for (int st : {1, 3, 7, 0, 2, 1}) { s.step(a, 0.03125f, st); s.get(a); s.get(a); }
        run("Odd and even step counts, steps = 0, and repeated reads", s);
    });
    pz::add_test("Replacing the state in the middle of a simulation", 1, [] {
        Seq s; int a = s.add_sim(3000, 1.f, -2.f, 3.f, 0.2f, 0.25f);
        s.set_state(a, 4); s.step(a, 0.0625f, 40); s.get(a);
        s.set_state(a, 5); s.get(a); s.step(a, 0.0625f, 40); s.get(a);
        run("Replacing the state in the middle of a simulation", s);
    });
    pz::add_test("Two simulations alive at the same time (different sizes and parameters)", 1, [] {
        Seq s; int a = s.add_sim(4000, 0.f, -9.75f, 0.f, 0.1f, 0.f), b = s.add_sim(777, 2.f, 0.f, -1.f, 0.8f, 2.f);
        s.set_state(a, 6); s.set_state(b, 7);
        for (int r = 0; r < 4; ++r) { s.step(a, 0.0625f, 10 + r); s.step(b, 0.125f, 5); s.get(b); s.get(a); }
        run("Two simulations alive at the same time (different sizes and parameters)", s);
    });
    pz::add_test("Many small steps: 300 calls of sim_step with 1 step each", 1, [] {
        Seq s; int a = s.add_sim(2000, 0.f, -9.75f, 0.f, 0.5f, 0.5f);
        s.set_state(a, 8);
        for (int i = 0; i < 300; ++i) { s.step(a, 0.015625f, 1); if (i % 100 == 99) s.get(a); }
        run("Many small steps: 300 calls of sim_step with 1 step each", s);
    });
    pz::add_test("n = 1,000,003 particles, 50 steps", 1, [] {
        Seq s; int a = s.add_sim(1000003, 0.f, -9.75f, 0.f, 0.25f, 0.5f);
        s.set_state(a, 9); s.step(a, 0.0625f, 50); s.get(a);
        run("n = 1,000,003 particles, 50 steps", s);
    });
    pz::add_test("n = 4,194,317 particles, 8 rounds of 100 steps, positions read after every round", 1, [] {
        Seq s; int a = s.add_sim(4194317, 0.5f, -9.75f, 0.25f, 0.4f, 0.5f);
        s.set_state(a, 11);
        for (int r = 0; r < 8; ++r) { s.step(a, 0.015625f, 100); s.get(a); }
        run("n = 4,194,317 particles, 8 rounds of 100 steps, positions read after every round", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
