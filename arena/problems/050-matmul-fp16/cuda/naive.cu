#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define T 16

// Naive: ignore the tensor cores. Convert to float and run the classic 16 x 16 shared-memory tiled SGEMM on
// the ordinary FP32 pipes, rounding to half at the end. Correct on any GPU, but the tensor cores deliver
// many times more FLOP/s than the CUDA cores on half data.
__global__ void hgemm_cuda_cores(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * T + ty, j = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = (i < M && k0 + tx < K) ? __half2float(A[(size_t)i * K + k0 + tx]) : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && j < N) ? __half2float(B[(size_t)(k0 + ty) * N + j]) : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (i < M && j < N) C[(size_t)i * N + j] = __float2half(acc);
}

void solve(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T);
    hgemm_cuda_cores<<<grid, block>>>(A, B, C, M, N, K);
}
