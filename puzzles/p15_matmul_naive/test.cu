#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int M, int N, int K) {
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
    dim3 block(16, 16), grid(pz::ceil_div(N, 16), pz::ceil_div(M, 16));
    pz::launch_info(grid, block);
    pz::info("shape", "C " + std::to_string(M) + "x" + std::to_string(N) + " = A " + std::to_string(M) + "x" +
                          std::to_string(K) + " * B " + std::to_string(K) + "x" + std::to_string(N));
    matmul_naive<<<grid, block>>>(dC.ptr(), dA.ptr(), dB.ptr(), M, N, K);
    pz::sync();

    pz::show("A", A, M, K);
    pz::show("B", B, K, N);
    pz::expect_close("C", dC.host(), expected, M, N, 1e-3, 1e-4);
    pz::check_guards(dC, "C");
}

int main(int argc, char** argv) {
    pz::add_test("2 x 2 x 2 (a single, mostly empty block)", 20, [] { run_case(2, 2, 2); });
    pz::add_test("M=17, N=33, K=9 (not multiples of 16)", 35, [] { run_case(17, 33, 9); });
    pz::add_test("M=40, N=24, K=50 (non-square, K larger than both)", 25, [] { run_case(40, 24, 50); });
    pz::add_test("256 x 256 x 256", 20, [] { run_case(256, 256, 256); }, true);
    return pz::run_all(argc, argv);
}
