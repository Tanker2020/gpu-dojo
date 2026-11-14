#include <cuda_runtime.h>
#include <math.h>

__global__ void relu_kernel(const float* x, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

void solve(const float* x, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(x, out, N);
}
