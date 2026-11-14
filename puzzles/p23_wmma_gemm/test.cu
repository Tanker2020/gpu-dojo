#include "harness.cuh"
#include <mma.h>
#include "user_kernel.cu"

static void run_case(int M, int N, int K, bool bench = false) {
    // Inputs are rounded to half first; the expected result is computed from the ROUNDED values in double.
    auto Af = pz::rand_floats((size_t)M * K, -1.f, 1.f, 2300 + M * 3 + K);
    auto Bf = pz::rand_floats((size_t)K * N, -1.f, 1.f, 2400 + N * 5 + K);
    std::vector<__half> A(Af.size()), B(Bf.size());
    for (size_t i = 0; i < Af.size(); ++i) { A[i] = __float2half(Af[i]); Af[i] = __half2float(A[i]); }
    for (size_t i = 0; i < Bf.size(); ++i) { B[i] = __float2half(Bf[i]); Bf[i] = __half2float(B[i]); }
    std::vector<float> expected((size_t)M * N);
    std::vector<double> row_acc(N);
    for (int i = 0; i < M; ++i) {                      // i-k-j order: cache friendly, still exact double sums
        std::fill(row_acc.begin(), row_acc.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            double a = Af[(size_t)i * K + k];
            for (int j = 0; j < N; ++j) row_acc[j] += a * (double)Bf[(size_t)k * N + j];
        }
        for (int j = 0; j < N; ++j) expected[(size_t)i * N + j] = (float)row_acc[j];
    }

    pz::DBuf<__half> dA(A), dB(B);
    pz::DBuf<float> dC((size_t)M * N);
    dim3 block(128), grid(pz::ceil_div(N, 32), pz::ceil_div(M, 32));
    pz::launch_info(grid, block);
    pz::info("shape", "C " + std::to_string(M) + "x" + std::to_string(N) + " = A " + std::to_string(M) + "x" +
                          std::to_string(K) + " * B " + std::to_string(K) + "x" + std::to_string(N));
    pz::info("16x16 tiles in C", std::to_string(M / 16) + " x " + std::to_string(N / 16) + ", warps launched: " +
                                     std::to_string(grid.x * grid.y * 4));
    wmma_gemm<<<grid, block>>>(dA.ptr(), dB.ptr(), dC.ptr(), M, N, K);
    pz::sync();

    if (!bench) {
        pz::show("A (rounded to half)", Af, M, K);
        pz::show("B (rounded to half)", Bf, K, N);
    }
    pz::expect_close("C", dC.host(), expected, M, N, 5e-2, 1e-2);
    pz::check_guards(dC, "C");

    if (bench) {
        std::string name = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        pz::bench(name, 0, 2.0 * M * N * K,
                  [&] { wmma_gemm<<<grid, block>>>(dA.ptr(), dB.ptr(), dC.ptr(), M, N, K); });
    }
}

int main(int argc, char** argv) {
    pz::add_test("16 x 16 x 16 (one tile; 3 of the block's 4 warps have nothing to do)", 20,
                 [] { run_case(16, 16, 16); });
    pz::add_test("M=48, N=80, K=32 (edge blocks contain warps whose tile is outside C)", 40,
                 [] { run_case(48, 80, 32); });
    pz::add_test("256 x 256 x 256", 20, [] { run_case(256, 256, 256); });
    pz::add_test("benchmark 2048 x 2048 x 2048", 20, [] { run_case(2048, 2048, 2048, true); }, true);
    return pz::run_all(argc, argv);
}
