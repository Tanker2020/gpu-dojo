#include <cuda_runtime.h>

// One thread per output element, dot product straight from global memory.
__global__ void linear_relu_kernel(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (b < batch && o < out_f) {
        float s = bias[o];
        for (int k = 0; k < in_f; ++k) s += X[(size_t)b * in_f + k] * W[(size_t)o * in_f + k];
        Y[(size_t)b * out_f + o] = s > 0.0f ? s : 0.0f;
    }
}

void solve(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    dim3 threads(16, 16);
    dim3 blocks((out_f + 15) / 16, (batch + 15) / 16);
    linear_relu_kernel<<<blocks, threads>>>(X, W, bias, Y, batch, in_f, out_f);
}
