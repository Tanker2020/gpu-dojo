#include <cuda_runtime.h>

// Alternative: a fixed-size grid where each thread loops over the array with a
// grid-stride loop. Same coalescing as the one-thread-per-element version; useful
// when N is much larger than the number of threads the GPU can keep resident.
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) C[i] = A[i] + B[i];
}

void solve(const float* A, const float* B, float* C, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1056) blocks = 1056;   // 66 SMs x 16 blocks
    vector_add<<<blocks, threads>>>(A, B, C, N);
}
