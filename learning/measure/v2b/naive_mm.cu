// p15: the puzzle's matmul_naive (reference solution) at four sizes, and a version in which x is the row instead of the column (the launch is swapped so the result is the same).
#include "bench.h"
#include SOLUTION_FILE

__global__ void matmul_xrow(float* C, const float* A, const float* B, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;      // x is the row
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}
int main(int argc, char** argv) {
    if (argc > 1) {      // profiling mode: one launch of the naive kernel at 1024 x 1024 x 1024
        int N = 1024; size_t n = (size_t)N * N; std::vector<float> h(n, 0.5f);
        float *A, *B, *C; cudaMalloc(&A, n * 4); cudaMalloc(&B, n * 4); cudaMalloc(&C, n * 4);
        cudaMemcpy(A, h.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(B, h.data(), n * 4, cudaMemcpyHostToDevice);
        matmul_naive<<<dim3(N / 16, N / 16), dim3(16, 16)>>>(C, A, B, N, N, N); cudaDeviceSynchronize();
        return 0;
    }
    wake_gpu();
    int bus, memclk; cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0); cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    double peak = 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9;
    int sizes[] = {256, 512, 1024, 2048};
    printf("{\"peak_gbs\":%.1f,\"items\":[", peak);
    for (int k = 0; k < 4; ++k) {
        int N = sizes[k]; size_t n = (size_t)N * N;
        std::vector<float> h(n); for (size_t i = 0; i < n; ++i) h[i] = (float)(((i * 7919) % 2001) - 1000) / 1000.f;
        float *A, *B, *C1, *C2; cudaMalloc(&A, n * 4); cudaMalloc(&B, n * 4); cudaMalloc(&C1, n * 4); cudaMalloc(&C2, n * 4);
        cudaMemcpy(A, h.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(B, h.data(), n * 4, cudaMemcpyHostToDevice);
        dim3 blk(16, 16), grid((N + 15) / 16, (N + 15) / 16);
        int reps = N <= 512 ? 50 : N == 1024 ? 10 : 3;
        Timing t1 = time_it([&] { matmul_naive<<<grid, blk>>>(C1, A, B, N, N, N); }, reps, 15);
        printf("%s{\"n\":%d,", k ? "," : "", N); print_t("naive", t1, N != 1024); 
        if (N == 1024) {
            Timing t2 = time_it([&] { matmul_xrow<<<grid, blk>>>(C2, A, B, N, N, N); }, reps, 15);
            print_t("xrow", t2);
            std::vector<float> r1(n), r2(n); cudaMemcpy(r1.data(), C1, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r2.data(), C2, n * 4, cudaMemcpyDeviceToHost);
            long bad = 0; for (size_t i = 0; i < n; ++i) bad += r1[i] != r2[i];
            printf("\"mismatches\":%ld", bad);
        }
        printf("}");
        cudaFree(A); cudaFree(B); cudaFree(C1); cudaFree(C2);
    }
    printf("]}\n");
    return 0;
}
