#include <cuda_runtime.h>

// Elementwise ops do not care about the matrix shape: treat A, B, C as flat arrays of M*N floats.
__global__ void add_flat(const float* A, const float* B, float* C, size_t total) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) C[i] = A[i] + B[i];
}

void solve(const float* A, const float* B, float* C, int M, int N) {
    size_t total = (size_t)M * N;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    add_flat<<<blocks, threads>>>(A, B, C, total);
}
