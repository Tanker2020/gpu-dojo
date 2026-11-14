#include <cuda_runtime.h>

// One thread per output element. idx[i] and out[i] are coalesced; src[idx[i]] is a random read.
__global__ void gather_kernel(const float* __restrict__ src, const int* __restrict__ idx, float* __restrict__ out, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = src[idx[i]];
}

void solve(const float* src, const int* idx, float* out, int M, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    gather_kernel<<<blocks, threads>>>(src, idx, out, M, N);
}
