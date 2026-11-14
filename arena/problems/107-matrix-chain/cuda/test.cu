#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const float* h_mats, const int* h_dims, int k, float* h_out);

// mode 0: scaled uniform floats keeping the chain product O(1); mode 1: small integers (exact)
static void run_case(const std::string& name, const std::vector<int>& d, int mode, const std::vector<float>* lit = nullptr, bool heavy = false) {
    int k = (int)d.size() - 1;
    size_t total = 0;
    for (int i = 0; i < k; ++i) total += (size_t)d[i] * d[i + 1];
    std::mt19937 g(99 + k * 7 + d[0]);
    std::vector<float> mats(total);
    if (lit) mats = *lit;
    else {
        size_t o = 0;
        for (int i = 0; i < k; ++i) {
            float a = std::sqrt(3.0f / (float)d[i]);   // variance 1/d[i] (rows of A_{i+1}): the product keeps variance 1/d[0]
            std::uniform_real_distribution<float> u(-a, a);
            for (size_t e = 0; e < (size_t)d[i] * d[i + 1]; ++e) mats[o + e] = mode == 1 ? (float)((int)(g() % 5) - 2) : u(g);
            o += (size_t)d[i] * d[i + 1];
        }
    }
    size_t outn = (size_t)d[0] * d[k];
    std::vector<float> exp(outn);
    reference(mats.data(), d.data(), k, exp.data());
    std::vector<float> canary(outn + 16, 1e30f);
    std::vector<int> dd = d;
    pz::param("k", std::to_string(k));
    if (total <= 64) { pz::show("h_dims", d); pz::show("h_mats", mats); }
    arena::var("k", k); arena::var("input_bytes", 4.0 * total + 4.0 * (k + 1)); arena::var("out_bytes", 4.0 * outn);
    arena::tracked(name, [&] { solve(mats.data(), dd.data(), k, canary.data()); });
    std::vector<float> got(canary.begin(), canary.begin() + outn);
    double mx = 0;
    for (float v : exp) mx = std::max(mx, (double)std::fabs(v));
    double tol = 1e-3 * mx + 1e-9;
    long long bad = -1; double worst = 0;
    for (size_t i = 0; i < outn; ++i) {
        double e = std::fabs((double)got[i] - exp[i]);
        if (!(e <= tol)) { if (bad < 0) bad = (long long)i; worst = std::max(worst, std::isfinite(e) ? e : 1e300); }
    }
    char b[256];
    if (bad < 0) snprintf(b, sizeof b, "all %zu values within 1e-3 * max|C| = %.3g", outn, tol);
    else snprintf(b, sizeof b, "h_out[%lld] = %.7g but expected %.7g (max error %.3g, allowed %.3g = 1e-3 * max|C|)", bad, got[bad], exp[bad], worst, tol);
    pz::expect_close("h_out", got, exp, d[0], d[k], tol, 0.0);
    if (bad >= 0) pz::record_check("tolerance", false, b);
    bool can = true;
    for (int i = 0; i < 16; ++i) can &= (canary[outn + i] == 1e30f);
    pz::expect_true("h_out bounds", can, can ? "no writes past the end of h_out" : "something wrote past the end of h_out");
    if (heavy) {
        long long cost; std::vector<std::vector<int>> sp;
        chain_split(d.data(), k, sp, &cost);
        arena::bench_wall(name, 4.0 * total, 2.0 * (double)cost, [&] { solve(mats.data(), dd.data(), k, canary.data()); }, 5);
    }
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    // Example 1: A1 = [[1,2,3],[4,5,6]] (2x3), A2 = [[1,0],[0,1],[1,1]] (3x2) -> [[4,5],[10,11]]
    std::vector<float> m1{1, 2, 3, 4, 5, 6, 1, 0, 0, 1, 1, 1};
    // Example 2: A1 = [1 2] (1x2), A2 = [3;4] (2x1), A3 = [5 6] (1x2)  ->  (A1 A2) A3 = [55 66]
    std::vector<float> m2{1, 2, 3, 4, 5, 6};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", {2, 3, 2}, 1, &m1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", {1, 2, 1, 2}, 1, &m2); }, false, true);
    pz::add_test("k = 1 (nothing to multiply)", 1, [] { run_case("k = 1 (nothing to multiply)", {5, 7}, 1); });
    pz::add_test("k = 5, ragged dims", 1, [] { run_case("k = 5, ragged dims", {7, 33, 1, 65, 31, 2}, 0); });
    pz::add_test("k = 12, dims 1..100", 1, [] { run_case("k = 12, dims 1..100", {61, 3, 97, 40, 1, 77, 18, 100, 5, 66, 31, 12, 49}, 0); });
    pz::add_test("k = 16, thin-fat alternation", 1, [] {
        std::vector<int> d; for (int i = 0; i < 17; ++i) d.push_back(i % 2 ? 10 : 300);
        run_case("k = 16, thin-fat alternation", d, 0); });
    pz::add_test("k = 20, 94 MB of matrices (bigger than the device budget)", 1, [] {
        std::vector<int> d{2048, 32, 256, 1536, 1024, 256, 1536, 2048, 1024, 2048, 1536, 1536, 1024, 32, 1024, 1536, 1024, 32, 2048, 1536, 32};
        run_case("k = 20, 94 MB of matrices (bigger than the device budget)", d, 0, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
