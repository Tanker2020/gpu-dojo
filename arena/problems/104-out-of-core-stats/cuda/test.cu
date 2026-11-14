#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const float* h_data, long long n, double* h_sum, float* h_min, float* h_max, unsigned int* h_hist);

static float gen_at(long long i) {   // skewed: u^2, so low bins are much fuller than high ones
    uint64_t z = (uint64_t)i * 0x9E3779B97F4A7C15ull + 777;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    float u = (float)(z >> 40) * (1.0f / 16777216.0f);    // [0, 1)
    return u * u;
}

static void fill(float* p, long long n) {
    for (long long i = 0; i < n; ++i) p[i] = gen_at(i);
    // plant the extremes where careless chunking loses them: min in the middle, max as the very last element
    p[n / 2] = 0.0f;
    if (n > 3) p[n / 3] = 1.0f / 256.0f;           // exactly on a bin edge (bin 1)
    p[n - 1] = 1.0f;                               // bin 255
    if (n > 8388609) { p[8388608] = 0.0f; p[8388607] = 1.0f; }   // around the boundary of a 32 MB chunk
}

static void run_case(const std::string& name, long long n, const std::vector<float>* lit = nullptr, bool heavy = false) {
    arena::HostBuf<float> data(n, true);
    if (lit) memcpy(data.p, lit->data(), n * 4); else fill(data.p, n);
    double esum; float emn, emx; unsigned int ehist[256];
    reference(data.p, n, &esum, &emn, &emx, ehist);
    double sum_abs = esum;                          // all values are >= 0
    double gsum = -1; float gmn = -1, gmx = -1; unsigned int ghist[256];
    for (int i = 0; i < 256; ++i) ghist[i] = 0xDEADBEEFu;
    pz::param("n", std::to_string(n));
    if (n <= 64) pz::show("h_data", std::vector<float>(data.p, data.p + n));
    arena::var("n", (double)n); arena::var("bytes", 4.0 * n);
    arena::tracked(name, [&] { solve(data.p, n, &gsum, &gmn, &gmx, ghist); });
    double tol = 1e-5 * sum_abs + 1e-9;
    char b[200];
    snprintf(b, sizeof b, "sum is %.12g, exact sum %.12g (allowed error %.3g)", gsum, esum, tol);
    pz::expect_true("sum", std::fabs(gsum - esum) <= tol, b);
    snprintf(b, sizeof b, "min is %.9g, expected %.9g", gmn, emn);
    pz::expect_true("min", gmn == emn, b);
    snprintf(b, sizeof b, "max is %.9g, expected %.9g", gmx, emx);
    pz::expect_true("max", gmx == emx, b);
    pz::expect_equal("hist", std::vector<unsigned int>(ghist, ghist + 256), std::vector<unsigned int>(ehist, ehist + 256), 16, 16);
    if (heavy) arena::bench_wall(name, 4.0 * n, 4.0 * n, [&] { solve(data.p, n, &gsum, &gmn, &gmx, ghist); }, 5);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::vector<float> e1{0.0f, 0.5f, 1.0f, 0.25f}, e2{0.75f};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 4, &e1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 1, &e2); }, false, true);
    pz::add_test("n = 255 (fewer values than bins)", 1, [] { run_case("n = 255 (fewer values than bins)", 255); });
    pz::add_test("n = 1,000,003", 1, [] { run_case("n = 1,000,003", 1000003); });
    pz::add_test("n = 33,554,435 (a chunk boundary inside the data)", 1, [] { run_case("n = 33,554,435 (a chunk boundary inside the data)", 33554435LL); });
    pz::add_test("n = 536,870,912 (2 GiB)", 1, [] { run_case("n = 536,870,912 (2 GiB)", 536870912LL, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
