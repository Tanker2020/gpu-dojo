#include "harness.cuh"
#define TILE 16
#include "user_kernel.cu"

static void run_case(int M, int N, int K, bool bench = false) {
    auto A = pz::rand_floats((size_t)M * K, -1.f, 1.f, 1000 + M * 3 + K);
    auto B = pz::rand_floats((size_t)K * N, -1.f, 1.f, 2000 + N * 5 + K);
    std::vector<float> expected((size_t)M * N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)A[(size_t)i * K + k] * B[(size_t)k * N + j];
            expected[(size_t)i * N + j] = (float)s;
        }

    pz::DBuf<float> dA(A), dB(B), dC((size_t)M * N);
    dim3 block(TILE, TILE), grid(pz::ceil_div(N, TILE), pz::ceil_div(M, TILE));
    pz::launch_info(grid, block);
    pz::info("shape", "C " + std::to_string(M) + "x" + std::to_string(N) + " = A " + std::to_string(M) + "x" +
                          std::to_string(K) + " * B " + std::to_string(K) + "x" + std::to_string(N));
    matmul_tiled<<<grid, block>>>(dC.ptr(), dA.ptr(), dB.ptr(), M, N, K);
    pz::sync();

    if (!bench) {
        pz::show("A", A, M, K);
        pz::show("B", B, K, N);
    }
    pz::expect_close("C", dC.host(), expected, M, N, 1e-3, 1e-4);
    pz::check_guards(dC, "C");

    if (bench) {
        std::string name = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        pz::bench(name, 0, 2.0 * M * N * K,
                  [&] { matmul_tiled<<<grid, block>>>(dC.ptr(), dA.ptr(), dB.ptr(), M, N, K); });
    }
}

int main(int argc, char** argv) {
    pz::add_test("16 x 16 x 16 (exactly one tile)", 15, [] { run_case(16, 16, 16); });
    pz::add_test("M=33, N=47, K=29 (partial tiles in every direction)", 30, [] { run_case(33, 47, 29); });
    pz::add_test("M=128, N=96, K=64", 25, [] { run_case(128, 96, 64); });
    pz::add_test("512 x 512 x 512", 15, [] { run_case(512, 512, 512); }, true);
    pz::add_test("benchmark 1024 x 1024 x 1024", 15, [] { run_case(1024, 1024, 1024, true); }, true);
    return pz::run_all(argc, argv);
}
