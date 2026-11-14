#include <cuda_runtime.h>
#include <math.h>

__global__ void leaky_relu_kernel(const float* x, float* out, float alpha, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        out[i] = v > 0.0f ? v : alpha * v;
    }
}

void solve(const float* x, float* out, float alpha, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    leaky_relu_kernel<<<blocks, threads>>>(x, out, alpha, N);
}
