#include <cuda_runtime.h>
#include <math.h>

__global__ void clip_kernel(const float* x, float* out, float lo, float hi, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        out[i] = fminf(fmaxf(v, lo), hi);
    }
}

void solve(const float* x, float* out, float lo, float hi, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    clip_kernel<<<blocks, threads>>>(x, out, lo, hi, N);
}
