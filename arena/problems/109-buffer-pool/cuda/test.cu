#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

// The API under test (the solver defines struct BufferPool).
struct BufferPool;
BufferPool* pool_create(size_t capacity_bytes);
void* pool_alloc(BufferPool* pool, size_t bytes);
void pool_free(BufferPool* pool, void* ptr);
void pool_destroy(BufferPool* pool);

namespace drv {
struct Rec { unsigned char* p; size_t n; unsigned id; };
__host__ __device__ inline unsigned char pat(unsigned id, size_t i) { return (unsigned char)(id * 37u + (unsigned)i * 11u + (unsigned)(i >> 8)); }
__global__ void fill(unsigned char* p, size_t n, unsigned id) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = pat(id, i);
}
__global__ void check(const Rec* recs, unsigned* bad) {
    Rec r = recs[blockIdx.x];
    for (size_t i = threadIdx.x; i < r.n; i += blockDim.x)
        if (r.p[i] != pat(r.id, i)) { atomicAdd(bad, 1u); break; }
}

struct Op { char t; int pool; int id; size_t size; };   // C create, A alloc (must succeed), N alloc (must be nullptr), F free, V verify all, D destroy
struct Live { int pool; unsigned char* p; size_t n; };

struct Player {
    int max_live;
    pz::DBuf<Rec> recs; pz::DBuf<unsigned> bad;
    explicit Player(int ml) : max_live(ml), recs(std::max(ml, 1)), bad(1) {}

    // Runs the sequence through the user's API. check=false: just issue the calls (benchmark). Returns "" or the first error.
    std::string play(const std::vector<Op>& ops, bool check) {
        std::map<int, BufferPool*> pools;
        std::map<int, Live> live;
        std::map<uintptr_t, std::pair<uintptr_t, int>> by_addr;           // start -> (end, id)
        std::string err;
        long long step = 0;
        for (const Op& o : ops) {
            ++step;
            if (!err.empty()) break;
            if (o.t == 'C') { pools[o.pool] = pool_create(o.size); continue; }
            if (o.t == 'D') { pool_destroy(pools[o.pool]); pools.erase(o.pool); continue; }
            if (o.t == 'A' || o.t == 'N') {
                void* p = pool_alloc(pools[o.pool], o.size);
                if (!check) {                                                // benchmark: every 4th block gets a small kernel
                    if (p) { live[o.id] = {o.pool, (unsigned char*)p, o.size}; if (o.id % 4 == 0) fill<<<4, 256>>>((unsigned char*)p, std::min<size_t>(o.size, 4096), (unsigned)o.id); }
                    continue;
                }
                char buf[256];
                if (o.t == 'N') {
                    if (p) { snprintf(buf, sizeof buf, "op %lld: pool_alloc(%zu bytes) returned %p, but the pool has no free block that large: it must return nullptr", step, o.size, p); err = buf; }
                    continue;
                }
                if (!p) { snprintf(buf, sizeof buf, "op %lld: pool_alloc(%zu bytes) returned nullptr although enough memory is free (live allocations: %zu)", step, o.size, live.size()); err = buf; continue; }
                uintptr_t a = (uintptr_t)p;
                if (a % 256) { snprintf(buf, sizeof buf, "op %lld: pool_alloc(%zu bytes) returned %p, which is not 256-byte aligned", step, o.size, p); err = buf; continue; }
                cudaPointerAttributes at;
                if (cudaPointerGetAttributes(&at, p) != cudaSuccess || at.type != cudaMemoryTypeDevice) {
                    cudaGetLastError();
                    snprintf(buf, sizeof buf, "op %lld: pool_alloc returned %p, which is not a device pointer", step, p); err = buf; continue;
                }
                auto nx = by_addr.lower_bound(a);
                bool clash = false; int other = -1;
                if (nx != by_addr.end() && nx->first < a + o.size) { clash = true; other = nx->second.second; }
                if (!clash && nx != by_addr.begin()) { auto pv = std::prev(nx); if (pv->second.first > a) { clash = true; other = pv->second.second; } }
                if (clash) {
                    snprintf(buf, sizeof buf, "op %lld: pool_alloc(%zu bytes) returned %p, which overlaps the live allocation #%d (two live allocations share memory)", step, o.size, p, other);
                    err = buf; continue;
                }
                live[o.id] = {o.pool, (unsigned char*)p, o.size};
                by_addr[a] = {a + o.size, o.id};
                fill<<<(unsigned)std::min<size_t>((o.size + 255) / 256, 1024), 256>>>((unsigned char*)p, o.size, (unsigned)o.id);   // the "kernel using the buffer"
                continue;
            }
            if (o.t == 'F') {
                auto it = live.find(o.id);
                pool_free(pools[o.pool], it->second.p);
                if (check) by_addr.erase((uintptr_t)it->second.p);
                live.erase(it);
                continue;
            }
            if (o.t == 'V' && check) {
                if (live.empty()) continue;
                std::vector<Rec> h;
                for (auto& kv : live) h.push_back({kv.second.p, kv.second.n, (unsigned)kv.first});
                pz::ck((cudaMemcpy)(recs.ptr(), h.data(), h.size() * sizeof(Rec), cudaMemcpyHostToDevice), "driver upload");   // driver traffic: not tracked
                bad.upload(std::vector<unsigned>{0});
                check_launch((int)h.size());
                unsigned b = bad.host()[0];
                if (b) { char buf[200]; snprintf(buf, sizeof buf, "op %lld: %u live allocation(s) no longer hold the pattern written into them: another allocation overlapped them, or the memory was reused while still live", step, b); err = buf; }
            }
        }
        for (auto& kv : pools) pool_destroy(kv.second);     // always clean up
        return err;
    }
    void check_launch(int n) { check<<<n, 256>>>(recs.ptr(), bad.ptr()); pz::sync("pattern check"); }
};
}  // namespace drv

using drv::Op;

// ---- sequence generators ---------------------------------------------------------------------------------------
static size_t rnd_size(std::mt19937& g, size_t maxsize) {            // log-uniform in [1, maxsize]
    double u = (g() & 0xFFFFFF) / 16777216.0;
    return std::max<size_t>(1, (size_t)std::exp(u * std::log((double)maxsize)));
}
// Random alloc/free mix on pool(s). Every 'A' is satisfiable by first-fit with coalescing (checked with RefPool) and
// the live bytes stay below live_frac of the capacity. Ends with live allocations still outstanding.
static std::vector<Op> random_ops(unsigned seed, int nops, const std::vector<size_t>& caps, size_t maxsize, double live_frac,
                                  int verify_every, int* max_live_out, bool destroy_at_end = true) {
    std::mt19937 g(seed);
    std::vector<Op> ops;
    std::vector<RefPool> ref;
    std::vector<std::vector<std::pair<int, long long>>> live(caps.size());   // per pool: (id, ref offset)
    for (size_t i = 0; i < caps.size(); ++i) { ops.push_back({'C', (int)i, 0, caps[i]}); ref.emplace_back(caps[i]); }
    int next_id = 1, cur_live = 0, max_live = 0;
    for (int k = 0; k < nops; ++k) {
        int pl = (int)(g() % caps.size());
        bool want_alloc = live[pl].empty() || (ref[pl].live_units * 256.0 < live_frac * caps[pl] && (g() % 100) < 55);
        if (want_alloc) {
            size_t sz = rnd_size(g, maxsize);
            long long off = ref[pl].alloc(sz);
            if (off >= 0) {
                int id = next_id++;
                live[pl].push_back({id, off}); ops.push_back({'A', pl, id, sz});
                max_live = std::max(max_live, ++cur_live);
                continue;
            }
        }
        if (!live[pl].empty()) {
            size_t j = g() % live[pl].size();
            auto e = live[pl][j];
            live[pl][j] = live[pl].back(); live[pl].pop_back();
            ref[pl].free(e.second); --cur_live;
            ops.push_back({'F', pl, e.first, 0});
        }
        if (verify_every && k % verify_every == verify_every - 1) ops.push_back({'V', 0, 0, 0});
    }
    if (verify_every) ops.push_back({'V', 0, 0, 0});
    if (destroy_at_end) for (size_t i = 0; i < caps.size(); ++i) ops.push_back({'D', (int)i, 0, 0});
    *max_live_out = max_live + 2;
    return ops;
}
static int count_live(const std::vector<Op>& ops) {
    int cur = 0, mx = 0;
    for (auto& o : ops) { if (o.t == 'A') mx = std::max(mx, ++cur); else if (o.t == 'F') --cur; }
    return mx + 2;
}

static void run_ops(const std::string& name, const std::vector<Op>& ops, const std::vector<size_t>& caps, bool heavy = false, bool show = false, int ml = 0) {
    if (!ml) ml = count_live(ops);
    drv::Player pl(ml);
    double pool_bytes = 0; int nalloc = 0;
    for (auto c : caps) pool_bytes += (double)c;
    for (auto& o : ops) if (o.t == 'A' || o.t == 'N') ++nalloc;
    pz::param("operations", std::to_string(ops.size()));
    if (show) {
        std::string s;
        for (auto& o : ops) {
            char b[64];
            if (o.t == 'C') snprintf(b, sizeof b, "create(%zu) ", o.size);
            else if (o.t == 'A' || o.t == 'N') snprintf(b, sizeof b, "alloc#%d(%zu) ", o.id, o.size);
            else if (o.t == 'F') snprintf(b, sizeof b, "free#%d ", o.id);
            else if (o.t == 'D') snprintf(b, sizeof b, "destroy ");
            else snprintf(b, sizeof b, "verify ");
            s += b;
        }
        pz::info("operations", s);
    }
    arena::var("pool_bytes", pool_bytes); arena::var("allocs", nalloc);
    std::string err;
    arena::tracked(name, [&] { err = pl.play(ops, true); });
    pz::expect_true("operation sequence", err.empty(), err.empty() ? "every allocation was valid, aligned, disjoint and kept its contents" : err);
    if (heavy) arena::bench_wall(name, 0, 0, [&] { pl.play(ops, false); }, 5);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    // Example 1: capacity 1024; fill the pool, observe nullptr when full, free one block and reuse it.
    std::vector<Op> e1{{'C', 0, 0, 1024}, {'A', 0, 0, 256}, {'A', 0, 1, 256}, {'A', 0, 2, 512}, {'N', 0, 3, 1},
                       {'V', 0, 0, 0}, {'F', 0, 1, 0}, {'A', 0, 3, 200}, {'V', 0, 0, 0}, {'F', 0, 0, 0}, {'F', 0, 2, 0}, {'F', 0, 3, 0}, {'D', 0, 0, 0}};
    // Example 2: capacity 256: one unit; after free it is available again; a full-capacity block works.
    std::vector<Op> e2{{'C', 0, 0, 256}, {'A', 0, 0, 1}, {'N', 0, 1, 1}, {'F', 0, 0, 0}, {'A', 0, 1, 256}, {'V', 0, 0, 0}, {'D', 0, 0, 0}};
    pz::add_test("Example 1", 1, [=] { run_ops("Example 1", e1, {1024}, false, true); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_ops("Example 2", e2, {256}, false, true); }, false, true);

    pz::add_test("500 tiny allocations (1..255 bytes) are all 256-byte aligned and disjoint", 1, [] {
        std::mt19937 g(5);
        std::vector<Op> ops{{'C', 0, 0, 1 << 20}};
        for (int i = 0; i < 500; ++i) ops.push_back({'A', 0, i, 1 + (size_t)(g() % 255)});
        ops.push_back({'V', 0, 0, 0}); ops.push_back({'D', 0, 0, 0});          // destroy with 500 live allocations
        run_ops("500 tiny allocations (1..255 bytes) are all 256-byte aligned and disjoint", ops, {1 << 20});
    });
    pz::add_test("Fill the pool, free in shuffled order, fill again", 1, [] {
        std::mt19937 g(6);
        std::vector<Op> ops{{'C', 0, 0, 65536}};
        for (int i = 0; i < 256; ++i) ops.push_back({'A', 0, i, 256});
        ops.push_back({'N', 0, 999, 1}); ops.push_back({'V', 0, 0, 0});
        std::vector<int> ids(256); for (int i = 0; i < 256; ++i) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), g);
        for (int i : ids) ops.push_back({'F', 0, i, 0});
        for (int i = 0; i < 256; ++i) ops.push_back({'A', 0, 1000 + i, 256});
        ops.push_back({'N', 0, 998, 1}); ops.push_back({'V', 0, 0, 0});
        for (int i = 0; i < 256; i += 2) ops.push_back({'F', 0, 1000 + i, 0});
        for (int i = 0; i < 128; ++i) ops.push_back({'A', 0, 2000 + i, 256});
        ops.push_back({'V', 0, 0, 0}); ops.push_back({'D', 0, 0, 0});
        run_ops("Fill the pool, free in shuffled order, fill again", ops, {65536});
    });
    pz::add_test("Neighbouring free blocks must merge (then one block of the whole pool)", 1, [] {
        std::vector<Op> ops{{'C', 0, 0, 262144}};
        for (int i = 0; i < 64; ++i) ops.push_back({'A', 0, i, 4096});
        for (int i = 1; i < 64; i += 2) ops.push_back({'F', 0, i, 0});                // holes of 4096 between live blocks
        ops.push_back({'V', 0, 0, 0});
        for (int i = 0; i < 64; i += 2) ops.push_back({'F', 0, i, 0});               // now everything is free
        ops.push_back({'A', 0, 101, 262144});                                       // only possible if all 64 holes merged
        ops.push_back({'V', 0, 0, 0}); ops.push_back({'F', 0, 101, 0});
        for (int i = 0; i < 64; ++i) ops.push_back({'A', 0, 200 + i, 4096});
        ops.push_back({'V', 0, 0, 0}); ops.push_back({'D', 0, 0, 0});
        run_ops("Neighbouring free blocks must merge (then one block of the whole pool)", ops, {262144});
    });
    pz::add_test("Exhaustion returns nullptr and the pool recovers", 1, [] {
        std::vector<Op> ops{{'C', 0, 0, 1 << 20}, {'A', 0, 0, (1 << 20) - 256}, {'N', 0, 1, 512}, {'A', 0, 1, 256}, {'N', 0, 2, 256}, {'N', 0, 3, (1 << 20) + 1},
                            {'V', 0, 0, 0}, {'F', 0, 0, 0}, {'A', 0, 2, (1 << 20) - 256}, {'N', 0, 4, 1}, {'V', 0, 0, 0}, {'D', 0, 0, 0}};
        run_ops("Exhaustion returns nullptr and the pool recovers", ops, {1 << 20});
    });
    pz::add_test("Two pools used at the same time", 1, [] {
        int ml; auto ops = random_ops(77, 1800, {1 << 20, 2 << 20}, 20000, 0.4, 150, &ml);
        run_ops("Two pools used at the same time", ops, {1 << 20, 2 << 20}, false, false, ml);
    });
    pz::add_test("4,000 random operations, sizes 1 B .. 100 KB, kernels writing into every block", 1, [] {
        int ml; auto ops = random_ops(2024, 4000, {8 << 20}, 100000, 0.4, 250, &ml);
        run_ops("4,000 random operations, sizes 1 B .. 100 KB, kernels writing into every block", ops, {8 << 20}, false, false, ml);
    });
    pz::add_test("40,000 operations on a 128 MiB pool (about 8,000 live blocks)", 1, [] {
        int ml; auto ops = random_ops(31337, 40000, {128u << 20}, 65536, 0.4, 4000, &ml);
        run_ops("40,000 operations on a 128 MiB pool (about 8,000 live blocks)", ops, {128u << 20}, true, false, ml);
    }, true);
    return pz::run_all(argc, argv);
}
