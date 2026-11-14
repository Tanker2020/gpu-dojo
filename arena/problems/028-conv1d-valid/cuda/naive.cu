#include <cuda_runtime.h>

// One thread per output, everything read straight from global memory (the caches absorb part of the reuse).
__global__ void conv1d_kernel(const float* input, const float* kernel, float* out, int N, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N - K + 1) {
        float s = 0.0f;
        for (int j = 0; j < K; ++j) s += input[i + j] * kernel[j];
        out[i] = s;
    }
}

void solve(const float* input, const float* kernel, float* out, int N, int K) {
    int outputs = N - K + 1;
    int threads = 256;
    int blocks = (outputs + threads - 1) / threads;
    conv1d_kernel<<<blocks, threads>>>(input, kernel, out, N, K);
}
