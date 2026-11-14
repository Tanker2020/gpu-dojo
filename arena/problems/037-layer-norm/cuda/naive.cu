#include <cuda_runtime.h>

// One thread per row, three serial passes. The 32 threads of a warp read addresses N floats apart at
// every step, and only M threads exist.
__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output,
                                  int M, int N, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    const float* x = input + (size_t)r * N;
    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += x[j];
    float mean = s / N;
    float q = 0.0f;
    for (int j = 0; j < N; ++j) { float d = x[j] - mean; q += d * d; }
    float inv = rsqrtf(q / N + eps);
    for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = (x[j] - mean) * inv * gamma[j] + beta[j];
}

void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 128;
    layer_norm_kernel<<<(M + threads - 1) / threads, threads>>>(input, gamma, beta, output, M, N, eps);
}
