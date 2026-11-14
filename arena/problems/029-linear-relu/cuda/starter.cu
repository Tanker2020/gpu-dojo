#include <cuda_runtime.h>

__global__ void linear_relu_kernel(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    // TODO: Y[b][o] = max(0, bias[o] + dot(X[b, :], W[o, :]))
}

// X (batch x in_f), W (out_f x in_f), bias (out_f), Y (batch x out_f): row-major device pointers.
void solve(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    dim3 threads(16, 16);
    dim3 blocks((out_f + 15) / 16, (batch + 15) / 16);
    linear_relu_kernel<<<blocks, threads>>>(X, W, bias, Y, batch, in_f, out_f);
}
