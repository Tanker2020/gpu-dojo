#include <cuda_runtime.h>

__global__ void saxpy_kernel(const float* x, const float* y, float* out, float a, int N) {
    // TODO: compute this thread's global index and write out[i] = a * x[i] + y[i]
}

// x, y, out are device pointers (already on the GPU). a is a plain float passed by value.
void solve(const float* x, const float* y, float* out, float a, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    saxpy_kernel<<<blocks, threads>>>(x, y, out, a, N);
}
