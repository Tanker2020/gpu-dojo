#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(uint32_t* h_data, long long n);

static uint32_t hash_at(uint64_t i) {
    uint64_t z = i * 0x9E3779B97F4A7C15ull + 4242;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) & 0xFFFFFFFFu);
}
static uint64_t mix64(uint32_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// mode: 0 random, 1 few distinct values (0..9), 2 all equal, 3 already sorted descending
static void run_case(const std::string& name, long long n, int mode, const std::vector<uint32_t>* lit = nullptr, bool heavy = false) {
    arena::HostBuf<uint32_t> d(n, true);
    for (long long i = 0; i < n; ++i)
        d.p[i] = lit ? (*lit)[i] : mode == 0 ? hash_at(i) : mode == 1 ? hash_at(i) % 10 : mode == 2 ? 123456789u : (uint32_t)(0xFFFFFFFFu - (uint32_t)(i * 15));
    uint64_t hsum = 0, hxor = 0;
    for (long long i = 0; i < n; ++i) { uint64_t m = mix64(d.p[i]); hsum += m; hxor ^= m * 31; }
    std::vector<uint32_t> exp;
    if (n <= 5000000) { exp.assign(d.p, d.p + n); reference(exp.data(), n); }
    std::vector<uint32_t> orig;
    if (heavy) orig.assign(d.p, d.p + n);                    // pristine copy so the benchmark can restore the input
    pz::param("n", std::to_string(n));
    if (n <= 64) pz::show("h_data", std::vector<uint32_t>(d.p, d.p + n));
    arena::var("n", (double)n); arena::var("bytes", 4.0 * n);
    arena::tracked(name, [&] { solve(d.p, n); });
    if (!exp.empty()) {
        pz::expect_equal("h_data", std::vector<uint32_t>(d.p, d.p + n), exp);
    } else {
        long long bad = -1;
        for (long long i = 1; i < n; ++i) if (d.p[i - 1] > d.p[i]) { bad = i; break; }
        uint64_t s2 = 0, x2 = 0;
        for (long long i = 0; i < n; ++i) { uint64_t m = mix64(d.p[i]); s2 += m; x2 ^= m * 31; }
        bool perm = (s2 == hsum && x2 == hxor);
        pz::record_check("sorted order", bad < 0, bad < 0 ? "ascending" : "h_data[" + std::to_string(bad - 1) + "] = " + std::to_string(d.p[bad - 1]) +
                         " > h_data[" + std::to_string(bad) + "] = " + std::to_string(d.p[bad]) + ": not sorted");
        pz::record_check("same keys as the input", perm, perm ? "the multiset of keys is unchanged (64-bit hash check)" :
                         "the output is not a permutation of the input (keys lost, duplicated or overwritten)");
    }
    if (heavy) arena::bench_wall(name, 8.0 * n, 0, [&] { solve(d.p, n); }, 3, [&] { memcpy(d.p, orig.data(), (size_t)n * 4); }, false);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::vector<uint32_t> e1{5, 3, 9, 3, 1}, e2{7};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 5, 0, &e1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 1, 0, &e2); }, false, true);
    pz::add_test("n = 100,003 (one chunk)", 1, [] { run_case("n = 100,003 (one chunk)", 100003, 0); });
    pz::add_test("n = 20,000,001 (three chunks, ragged tail)", 1, [] { run_case("n = 20,000,001 (three chunks, ragged tail)", 20000001, 0); }, true);
    pz::add_test("n = 33,554,437, keys 0..9 (heavy duplicates)", 1, [] { run_case("n = 33,554,437, keys 0..9 (heavy duplicates)", 33554437, 1); }, true);
    pz::add_test("n = 40,000,000, all keys equal", 1, [] { run_case("n = 40,000,000, all keys equal", 40000000, 2); }, true);
    pz::add_test("n = 30,000,000, descending", 1, [] { run_case("n = 30,000,000, descending", 30000000, 3); }, true);
    pz::add_test("n = 268,435,456 (1 GiB)", 1, [] { run_case("n = 268,435,456 (1 GiB)", 268435456LL, 0, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
