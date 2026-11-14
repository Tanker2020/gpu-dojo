#include <cuda_runtime.h>

#define T 16

// Classic shared-memory tiling (the tiled-matmul puzzle): each 16 x 16 block loads a 16 x 16 tile of A and of B
// per step, every loaded element is reused 16 times. One output per thread, so the FMA : shared-load ratio is
// still 1 : 2: the global traffic is fixed, the FP32 units are still starved.
__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * T + ty, j = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (i < M && k0 + tx < K) ? A[(size_t)i * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && j < N) ? B[(size_t)(k0 + ty) * N + j] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (i < M && j < N) {
        float* c = &C[(size_t)i * N + j];
        *c = beta == 0.0f ? alpha * acc : alpha * acc + beta * *c;
    }
}

void solve(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T);
    gemm_tiled<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
}
