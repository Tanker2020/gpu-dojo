// Times the naive (puzzle 15 style) and tiled (puzzle 16 reference) matmul kernels on this GPU. Output: JSON on stdout.
// The kernels are the puzzle files themselves: puzzles/p16_matmul_tiled/naive.cu and solution.cu, unmodified.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#define TILE 16
#define matmul_tiled matmul_naive
#include NAIVE_FILE
#undef matmul_tiled
#include SOLUTION_FILE

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class F> static void time_it(F f, int reps, int samples, double* med, double* mn, double* mx) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    std::vector<double> t;
    for (int s = 0; s < samples; ++s) {
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms / reps);
    }
    *med = median(t); *mn = *std::min_element(t.begin(), t.end()); *mx = *std::max_element(t.begin(), t.end());
}

int main(int argc, char** argv) {
    std::vector<int> sizes = {256, 512, 1024, 2048};
    if (argc > 2) sizes = {atoi(argv[2])};   // single size (used under ncu)
    bool first = true;
    printf("{\"variant\":\"%s\",\"results\":[", argc > 1 ? argv[1] : "default");
    for (int n : sizes) {
        size_t cnt = (size_t)n * n;
        std::vector<float> hA(cnt), hB(cnt);
        for (size_t i = 0; i < cnt; ++i) { hA[i] = (float)((i * 7) % 13 - 6) / 8.f; hB[i] = (float)((i * 5) % 11 - 5) / 8.f; }
        float *A, *B, *C1, *C2; cudaMalloc(&A, cnt * 4); cudaMalloc(&B, cnt * 4); cudaMalloc(&C1, cnt * 4); cudaMalloc(&C2, cnt * 4);
        cudaMemcpy(A, hA.data(), cnt * 4, cudaMemcpyHostToDevice); cudaMemcpy(B, hB.data(), cnt * 4, cudaMemcpyHostToDevice);
        dim3 block(TILE, TILE), grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
        double nm, nmn, nmx, tm, tmn, tmx;
        int reps = n >= 2048 ? 3 : 10;
        time_it([&] { matmul_naive<<<grid, block>>>(C1, A, B, n, n, n); }, reps, 15, &nm, &nmn, &nmx);
        time_it([&] { matmul_tiled<<<grid, block>>>(C2, A, B, n, n, n); }, reps, 15, &tm, &tmn, &tmx);
        std::vector<float> h1(cnt), h2(cnt);
        cudaMemcpy(h1.data(), C1, cnt * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h2.data(), C2, cnt * 4, cudaMemcpyDeviceToHost);
        double maxdiff = 0; for (size_t i = 0; i < cnt; ++i) maxdiff = std::max(maxdiff, (double)fabsf(h1[i] - h2[i]));
        double flop = 2.0 * n * n * n;
        printf("%s{\"n\":%d,\"naive_ms\":%.4f,\"naive_ms_min\":%.4f,\"naive_ms_max\":%.4f,\"tiled_ms\":%.4f,\"tiled_ms_min\":%.4f,\"tiled_ms_max\":%.4f,\"naive_gflops\":%.0f,\"tiled_gflops\":%.0f,\"ratio_naive_over_tiled\":%.3f,\"max_abs_diff\":%.2e}",
               first ? "" : ",", n, nm, nmn, nmx, tm, tmn, tmx, flop / nm / 1e6, flop / tm / 1e6, nm / tm, maxdiff);
        first = false;
        cudaFree(A); cudaFree(B); cudaFree(C1); cudaFree(C2);
    }
    printf("]}\n");
    return 0;
}
