#include <cuda_runtime.h>

// One flat 1D index over the whole matrix; i and j recovered by division.
__global__ void outer_kernel(const float* u, const float* v, float* out, int M, int N) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < (size_t)M * N) out[k] = u[k / N] * v[k % N];
}

void solve(const float* u, const float* v, float* out, int M, int N) {
    size_t total = (size_t)M * N;
    int threads = 256;
    outer_kernel<<<(unsigned)((total + threads - 1) / threads), threads>>>(u, v, out, M, N);
}
