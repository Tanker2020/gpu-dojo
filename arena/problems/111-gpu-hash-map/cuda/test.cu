#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct Map).
struct Map;
Map* map_create(int initial_capacity);
void map_insert(Map* m, const uint32_t* h_keys, const uint32_t* h_values, int n);
void map_lookup(Map* m, const uint32_t* h_keys, int n, uint32_t* h_values, uint8_t* h_found);
void map_erase(Map* m, const uint32_t* h_keys, int n);
int map_size(Map* m);
void map_destroy(Map* m);

namespace drv {
typedef std::vector<uint32_t> V;
struct Op { char t; V keys, vals, ev; std::vector<uint8_t> ef; int esize = 0; };   // I insert, L lookup, E erase, S size

// A sequence of operations together with the expected results, computed by the reference as the sequence is built.
struct Seq {
    int initial = 8;
    std::vector<Op> ops;
    RefMap ref;
    int peak_live = 0, max_batch = 0, calls = 0;
    double in_bytes = 0, out_bytes = 0;
    void upd() { peak_live = std::max(peak_live, ref.size()); }
    void insert(const V& k, const V& v) {
        Op o; o.t = 'I'; o.keys = k; o.vals = v; ref.insert(k.data(), v.data(), (int)k.size());
        in_bytes += 8.0 * k.size(); max_batch = std::max<int>(max_batch, (int)k.size()); ++calls; ops.push_back(std::move(o)); upd();
    }
    void lookup(const V& k) {
        Op o; o.t = 'L'; o.keys = k; o.ev.resize(k.size()); o.ef.resize(k.size());
        ref.lookup(k.data(), (int)k.size(), o.ev.data(), o.ef.data());
        in_bytes += 4.0 * k.size(); out_bytes += 5.0 * k.size(); max_batch = std::max<int>(max_batch, (int)k.size()); ++calls; ops.push_back(std::move(o));
    }
    void erase(const V& k) {
        Op o; o.t = 'E'; o.keys = k; ref.erase(k.data(), (int)k.size());
        in_bytes += 4.0 * k.size(); max_batch = std::max<int>(max_batch, (int)k.size()); ++calls; ops.push_back(std::move(o));
    }
    void size() { Op o; o.t = 'S'; o.esize = ref.size(); out_bytes += 4; ++calls; ops.push_back(std::move(o)); }
};

// Runs the sequence through the user's API. check=false: only issue the calls (benchmark).
static std::string play(const Seq& s, bool check) {
    Map* m = map_create(s.initial);
    std::string err;
    int step = 0;
    size_t maxn = 0;
    for (auto& o : s.ops) maxn = std::max(maxn, o.keys.size());
    V ov(maxn + 16); std::vector<uint8_t> of(maxn + 16);
    for (auto& o : s.ops) {
        ++step;
        size_t n = o.keys.size();
        if (o.t == 'I') map_insert(m, o.keys.data(), o.vals.data(), (int)n);
        else if (o.t == 'E') map_erase(m, o.keys.data(), (int)n);
        else if (o.t == 'S') {
            int z = map_size(m);
            if (check && err.empty() && z != o.esize) { char b[200]; snprintf(b, sizeof b, "op %d: map_size() = %d, expected %d", step, z, o.esize); err = b; }
        } else {
            std::fill(ov.begin(), ov.begin() + n + 16, 0xCDCDCDCDu); std::fill(of.begin(), of.begin() + n + 16, (uint8_t)0xCD);
            map_lookup(m, o.keys.data(), (int)n, ov.data(), of.data());
            if (check && err.empty()) {
                size_t bad = 0, first = 0;
                for (size_t i = 0; i < n; ++i)
                    if (of[i] != o.ef[i] || ov[i] != o.ev[i]) { if (!bad) first = i; ++bad; }
                bool canary = true;
                for (int i = 0; i < 16; ++i) canary &= (ov[n + i] == 0xCDCDCDCDu && of[n + i] == 0xCD);
                char b[320];
                if (bad) {
                    snprintf(b, sizeof b, "op %d (lookup of %zu keys): %zu wrong. First: key %u -> found=%d value=%u, expected found=%d value=%u%s",
                             step, n, bad, o.keys[first], (int)of[first], ov[first], (int)o.ef[first], o.ev[first],
                             (of[first] != o.ef[first] ? "" : ""));
                    if (o.ef[first] == 0 && of[first] == 0 && ov[first] != 0) {}
                    err = b;
                } else if (!canary) { snprintf(b, sizeof b, "op %d: map_lookup wrote past the end of its n-element output arrays", step); err = b; }
            }
        }
    }
    map_destroy(m);
    return err;
}

static void run(const std::string& name, const Seq& s, bool heavy = false, bool show = false) {
    pz::param("initial capacity", std::to_string(s.initial)); pz::param("calls", std::to_string(s.calls));
    if (show) {
        std::string t = "map_create(" + std::to_string(s.initial) + ")  ";
        auto list = [](const V& v, bool hex = false) { std::string r = "["; for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + std::to_string(v[i]); return r + "]"; };
        for (auto& o : s.ops) {
            if (o.t == 'I') t += "insert(" + list(o.keys) + ", " + list(o.vals) + ")  ";
            else if (o.t == 'E') t += "erase(" + list(o.keys) + ")  ";
            else if (o.t == 'S') t += "size() -> " + std::to_string(o.esize) + "  ";
            else { t += "lookup(" + list(o.keys) + ") -> found " + std::to_string(o.ef.size()) + " entries  "; }
        }
        pz::info("operations", t);
    }
    arena::var("peak_live", s.peak_live); arena::var("max_batch", s.max_batch); arena::var("calls", s.calls + 2);
    arena::var("lg", std::ceil(std::log2((double)s.peak_live + s.max_batch + 1)));
    arena::var("in_bytes", s.in_bytes); arena::var("out_bytes", s.out_bytes);
    std::string err;
    arena::tracked(name, [&] { err = play(s, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every lookup and size() matched the reference" : err);
    if (heavy) arena::bench_wall(name, s.in_bytes + s.out_bytes, 0, [&] { play(s, false); }, 5);
}

static uint32_t rkey(std::mt19937& g) { uint32_t k; do k = g(); while (k >= 0xFFFFFFFEu); return k; }
static V rkeys(std::mt19937& g, size_t n) { V v(n); for (auto& x : v) x = rkey(g); return v; }
static V rvals(std::mt19937& g, size_t n) { V v(n); for (auto& x : v) x = g(); return v; }
}  // namespace drv

#include "user_kernel.cu"

int main(int argc, char** argv) {
    using namespace drv;
    pz::add_test("Example 1", 1, [] {
        Seq s; s.initial = 4;
        s.insert({5, 7, 5}, {10, 20, 30}); s.lookup({5, 7, 9}); s.size();
        run("Example 1", s, false, true);
    }, false, true);
    pz::add_test("Example 2", 1, [] {
        Seq s; s.initial = 4;
        s.insert({1, 2, 3}, {100, 200, 300}); s.erase({2, 2, 9}); s.lookup({1, 2, 3}); s.insert({2}, {7}); s.lookup({2}); s.size();
        run("Example 2", s, false, true);
    }, false, true);
    pz::add_test("Duplicate keys inside one batch: the last occurrence wins", 1, [] {
        std::mt19937 g(21); Seq s; s.initial = 8;
        V base = rkeys(g, 50), k, v;
        for (int i = 0; i < 20000; ++i) { k.push_back(base[g() % 50]); v.push_back(i); }
        s.insert(k, v); s.lookup(base); s.size();
        k.clear(); v.clear();
        for (int i = 0; i < 5000; ++i) { k.push_back(base[g() % 20]); v.push_back(100000 + i); }
        s.insert(k, v); s.lookup(base); s.size();
        run("Duplicate keys inside one batch: the last occurrence wins", s);
    });
    pz::add_test("Key 0 and the largest legal keys", 1, [] {
        Seq s; s.initial = 4;
        V k{0, 1, 2, 0xFFFFFFFDu, 0xFFFFFFFCu, 0x80000000u, 0x7FFFFFFFu, 0x40000000u}, v{10, 11, 12, 13, 14, 15, 16, 17};
        s.insert(k, v);
        V q = k; q.push_back(3); q.push_back(0xFFFFFFFBu); q.push_back(0x80000001u);
        s.lookup(q); s.erase({0, 0xFFFFFFFDu}); s.lookup(q); s.insert({0}, {99}); s.lookup(q); s.size();
        run("Key 0 and the largest legal keys", s);
    });
    pz::add_test("Empty map, empty batches, absent keys", 1, [] {
        Seq s; s.initial = 1;
        s.lookup({1, 2, 3, 0}); s.erase({5, 6}); s.size(); s.insert({}, {}); s.lookup({}); s.erase({});
        s.insert({9}, {90}); s.size(); s.lookup({9, 10}); s.erase({9}); s.erase({9}); s.size(); s.lookup({9});
        run("Empty map, empty batches, absent keys", s);
    });
    pz::add_test("Colliding keys: multiples of 65,536 and of 2^20", 1, [] {
        std::mt19937 g(22); Seq s; s.initial = 64;
        V k1, k2, k3, q;
        for (uint32_t i = 0; i < 5000; ++i) k1.push_back(i * 65536u);
        for (uint32_t i = 1; i < 2000; ++i) k2.push_back(i << 20);
        for (uint32_t i = 1; i < 200; ++i) k3.push_back(i << 24);
        s.insert(k1, rvals(g, k1.size())); s.insert(k2, rvals(g, k2.size())); s.insert(k3, rvals(g, k3.size()));
        for (auto* kk : {&k1, &k2, &k3}) for (uint32_t x : *kk) { q.push_back(x); q.push_back(x + 1); }
        s.lookup(q); s.size();
        run("Colliding keys: multiples of 65,536 and of 2^20", s);
    });
    pz::add_test("Erase every other key, then look everything up (probing past tombstones)", 1, [] {
        std::mt19937 g(23); Seq s; s.initial = 16;
        V k, odd, even, all;
        for (uint32_t i = 0; i < 20000; ++i) { k.push_back(1000 + i * 3); (i & 1 ? odd : even).push_back(1000 + i * 3); }
        s.insert(k, rvals(g, k.size())); s.erase(odd); s.lookup(k);
        V some; for (size_t i = 0; i < odd.size(); i += 3) some.push_back(odd[i]);
        s.insert(some, rvals(g, some.size())); s.lookup(k); s.erase(even); s.lookup(k); s.size();
        s.insert(k, rvals(g, k.size())); s.lookup(k); s.size();
        run("Erase every other key, then look everything up (probing past tombstones)", s);
    });
    pz::add_test("Fuzz: 600 random operations on 300 keys, starting from capacity 2", 1, [] {
        std::mt19937 g(24); Seq s; s.initial = 2;
        V uni = rkeys(g, 300);
        for (int step = 0; step < 600; ++step) {
            int n = 1 + (int)(g() % 40), r = (int)(g() % 10);
            V k; for (int i = 0; i < n; ++i) k.push_back(uni[g() % 300]);
            if (r < 5) s.insert(k, rvals(g, n)); else if (r < 8) s.erase(k); else s.lookup(k);
            if (step % 3 == 0) s.lookup(uni);
            if (step % 25 == 0) s.size();
        }
        s.lookup(uni); s.size();
        run("Fuzz: 600 random operations on 300 keys, starting from capacity 2", s);
    });
    pz::add_test("Growth: from capacity 2 to 300,000 keys in 40 batches", 1, [] {
        std::mt19937 g(25); Seq s; s.initial = 2;
        V all;
        for (int b = 0; b < 40; ++b) {
            V k = rkeys(g, 7500); all.insert(all.end(), k.begin(), k.end());
            s.insert(k, rvals(g, k.size()));
            if (b % 10 == 9) { V q = rkeys(g, 5000); for (int i = 0; i < 20000; ++i) q.push_back(all[g() % all.size()]); s.lookup(q); s.size(); }
        }
        run("Growth: from capacity 2 to 300,000 keys in 40 batches", s);
    });
    pz::add_test("Churn: 1,000 live keys, 300 rounds of erasing the oldest and inserting new ones", 1, [] {
        std::mt19937 g(26); Seq s; s.initial = 1000;
        std::vector<V> gen;
        gen.push_back(rkeys(g, 1000)); s.insert(gen[0], rvals(g, 1000));
        for (int r = 1; r <= 300; ++r) {
            s.erase(gen[r - 1]);
            gen.push_back(rkeys(g, 1000)); s.insert(gen[r], rvals(g, 1000));
            V q; for (int i = 0; i < 150; ++i) q.push_back(gen[r][g() % 1000]);
            for (int i = 0; i < 50; ++i) q.push_back(gen[r - 1][g() % 1000]);       // just erased: must be absent
            s.lookup(q);
            if (r % 20 == 0) s.size();
        }
        run("Churn: 1,000 live keys, 300 rounds of erasing the oldest and inserting new ones", s);
    });
    pz::add_test("Mixed workload: 1.2 million inserts, 3.6 million lookups, erases, re-inserts and churn", 1, [] {
        std::mt19937 g(27); Seq s; s.initial = 1000;
        V all;
        auto pick = [&](size_t n, double hit) { V q; q.reserve(n); for (size_t i = 0; i < n; ++i) q.push_back((g() % 1000 < hit * 1000 && !all.empty()) ? all[g() % all.size()] : rkey(g)); return q; };
        for (int b = 0; b < 6; ++b) { V k = rkeys(g, 200000); all.insert(all.end(), k.begin(), k.end()); s.insert(k, rvals(g, k.size())); s.lookup(pick(400000, 0.5)); }
        for (int b = 0; b < 3; ++b) {
            V e; for (int i = 0; i < 100000; ++i) e.push_back(all[g() % all.size()]);
            s.erase(e); s.lookup(pick(400000, 0.5));
            V k = rkeys(g, 75000); k.insert(k.end(), e.begin(), e.begin() + 75000);          // new keys and re-inserted ones, with repeats
            for (int i = 0; i < 20000; ++i) k.push_back(k[g() % k.size()]);
            all.insert(all.end(), k.begin(), k.end()); s.insert(k, rvals(g, k.size())); s.lookup(pick(400000, 0.5));
        }
        for (int r = 0; r < 40; ++r) {
            V e; for (int i = 0; i < 20000; ++i) e.push_back(all[g() % all.size()]);
            s.erase(e); V k = rkeys(g, 20000); all.insert(all.end(), k.begin(), k.end()); s.insert(k, rvals(g, k.size()));
        }
        s.size(); s.lookup(pick(400000, 0.5));
        run("Mixed workload: 1.2 million inserts, 3.6 million lookups, erases, re-inserts and churn", s, true);
    }, true);
    return pz::run_all(argc, argv);
}
