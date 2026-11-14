#include <cuda_runtime.h>
#include <math.h>

__global__ void sigmoid_kernel(const float* x, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        out[i] = 1.0f / (1.0f + expf(-v));
    }
}

void solve(const float* x, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    sigmoid_kernel<<<blocks, threads>>>(x, out, N);
}
