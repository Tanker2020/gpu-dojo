#include <cuda_runtime.h>

// One thread per element. Consecutive threads touch consecutive addresses, so every
// warp issues fully coalesced 128-byte loads and stores. The kernel is memory-bound:
// 12 bytes of traffic (two loads, one store) for a single add.
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

void solve(const float* A, const float* B, float* C, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vector_add<<<blocks, threads>>>(A, B, C, N);
}
