#include <cuda_runtime.h>

__global__ void gather_kernel(const float* src, const int* idx, float* out, int M, int N) {
    // TODO: out[i] = src[idx[i]]
}

// src (M floats), idx (N ints) and out (N floats) are device pointers.
void solve(const float* src, const int* idx, float* out, int M, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    gather_kernel<<<blocks, threads>>>(src, idx, out, M, N);
}
