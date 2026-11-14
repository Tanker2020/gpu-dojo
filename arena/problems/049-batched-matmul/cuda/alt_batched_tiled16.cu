#include <cuda_runtime.h>

#define T 16

// The same 16 x 16 shared-memory tiling, but the batch is the third grid dimension: one launch for everything.
// Removes the launch overhead; the kernel is still one output per thread, with a 1 : 2 FMA : shared-load ratio.
__global__ void mm_tiled_batched(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    const float* a = A + (size_t)blockIdx.z * M * K;
    const float* b = B + (size_t)blockIdx.z * K * N;
    float* c = C + (size_t)blockIdx.z * M * N;
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * T + ty, j = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (i < M && k0 + tx < K) ? a[(size_t)i * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && j < N) ? b[(size_t)(k0 + ty) * N + j] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (i < M && j < N) c[(size_t)i * N + j] = acc;
}

void solve(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T, batch);
    mm_tiled_batched<<<grid, block>>>(A, B, C, M, N, K);
}
