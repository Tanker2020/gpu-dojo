#include <cuda_runtime.h>

#define T 16

// Naive: reuse the single-matrix kernel and call it once per matrix from a host loop (what you get by wrapping
// the previous problem's solve() in a for loop). The kernel itself is the classic 16 x 16 shared-memory tiling.
// With 8 matrices of 1024 x 1024 that is fine (8 big launches). With 4096 matrices of 64 x 64 it is 4096 launches
// of 16 blocks each: the GPU is mostly idle and launch overhead dominates.
__global__ void mm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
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
    if (i < M && j < N) C[(size_t)i * N + j] = acc;
}

void solve(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T);
    for (int b = 0; b < batch; ++b)
        mm_tiled<<<grid, block>>>(A + (size_t)b * M * K, B + (size_t)b * K * N, C + (size_t)b * M * N, M, N, K);
}
