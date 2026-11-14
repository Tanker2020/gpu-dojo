#include <cuda_runtime.h>

__global__ void conv1d_kernel(const float* input, const float* kernel, float* out, int N, int K) {
    // TODO: out[i] = sum_j input[i + j] * kernel[j]
}

// input (N floats), kernel (K floats) and out (N - K + 1 floats) are device pointers.
void solve(const float* input, const float* kernel, float* out, int N, int K) {
    int outputs = N - K + 1;
    int threads = 256;
    int blocks = (outputs + threads - 1) / threads;
    conv1d_kernel<<<blocks, threads>>>(input, kernel, out, N, K);
}
