#include <cuda_runtime.h>
#include <cstdint>

// One thread per output element: a plain k loop that multiplies two int8 values (promoted to int) and accumulates in an int.
__global__ void gemm_naive(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    int acc = 0;
    for (int k = 0; k < K; ++k) acc += (int)A[(size_t)i * K + k] * (int)B[(size_t)k * N + j];
    C[(size_t)i * N + j] = acc;
}

void solve(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    dim3 block(32, 8), grid((N + 31) / 32, (M + 7) / 8);
    gemm_naive<<<grid, block>>>(A, B, C, M, N, K);
}
