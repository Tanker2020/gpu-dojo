#include <cuda_runtime.h>

__global__ void interleave_kernel(const float* a, const float* b, float* out, int N) {
    // TODO: thread i writes out[2*i] = a[i] and out[2*i + 1] = b[i]
}

// a and b hold N floats each, out holds 2N floats. All are device pointers.
void solve(const float* a, const float* b, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    interleave_kernel<<<blocks, threads>>>(a, b, out, N);
}
