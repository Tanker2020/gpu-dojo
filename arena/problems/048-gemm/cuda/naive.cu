#include <cuda_runtime.h>

// Naive: one thread per element of C, the whole k loop in global memory. Consecutive threads (x = column) read
// consecutive elements of B (coalesced) and the same element of A (a broadcast), so the accesses are well
// shaped, but every element of A and B is fetched from the L1/L2 once per OUTPUT it contributes to: 2 loads
// per FMA. The kernel is bound by load/store throughput, far below the FP32 peak.
__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
    float* c = &C[(size_t)i * N + j];
    *c = beta == 0.0f ? alpha * acc : alpha * acc + beta * *c;
}

void solve(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    dim3 block(32, 8), grid((N + 31) / 32, (M + 7) / 8);
    gemm_naive<<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
}
