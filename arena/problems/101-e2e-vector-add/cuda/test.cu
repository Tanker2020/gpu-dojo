#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const float* h_A, const float* h_B, float* h_C, int N);

static void run_case(const std::string& name, int N, const std::vector<float>* litA, const std::vector<float>* litB, bool heavy = false) {
    std::vector<float> A = litA ? *litA : pz::rand_floats(N, -1000.f, 1000.f, 1001 + N);
    std::vector<float> B = litB ? *litB : pz::rand_floats(N, -1000.f, 1000.f, 2002 + N);
    std::vector<float> exp(N);
    reference(A.data(), B.data(), exp.data(), N);
    arena::HostBuf<float> hA(N, false), hB(N, false), hC(N + 64, false);
    memcpy(hA.p, A.data(), N * 4); memcpy(hB.p, B.data(), N * 4);
    memset(hC.p, 0x7F, (N + 64) * 4);                    // output + a 64-float canary after it
    pz::param("N", std::to_string(N));
    if (N <= 64) { pz::show("h_A", A); pz::show("h_B", B); }
    arena::var("N", N);
    arena::tracked(name, [&] { solve(hA.p, hB.p, hC.p, N); });
    std::vector<float> got(hC.p, hC.p + N);
    pz::expect_close("h_C", got, exp, 1, -1, 1e-6, 1e-6);
    bool canary = true;
    for (int i = 0; i < 64; ++i) { unsigned u; memcpy(&u, hC.p + N + i, 4); canary &= (u == 0x7F7F7F7Fu); }
    pz::expect_true("h_C bounds", canary, canary ? "no writes past the end of h_C" : "something wrote past the end of h_C (host memory)");
    if (heavy)
        arena::bench_wall("N = " + std::to_string(N), 12.0 * N, N, [&] { solve(hA.p, hB.p, hC.p, N); });
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::vector<float> a1{1, 2, 3, 4}, b1{5, 6, 7, 8}, a2{1.5f, -1, 0}, b2{0.5f, 1, 0};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 4, &a1, &b1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 3, &a2, &b2); }, false, true);
    pz::add_test("N = 1", 1, [] { run_case("N = 1", 1, nullptr, nullptr); });
    pz::add_test("N = 257 (not a multiple of the block size)", 1, [] { run_case("N = 257 (not a multiple of the block size)", 257, nullptr, nullptr); });
    pz::add_test("N = 1,000,003", 1, [] { run_case("N = 1,000,003", 1000003, nullptr, nullptr); });
    pz::add_test("N = 25,000,000", 1, [] { run_case("N = 25,000,000", 25000000, nullptr, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
