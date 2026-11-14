#include <cuda_runtime.h>

// One thread per row. The 32 threads of a warp read addresses N floats apart at every step, and only M
// threads exist in total.
__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    const float* x = input + (size_t)r * N;
    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += x[j] * x[j];
    float f = rsqrtf(s / N + eps);
    for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = x[j] * f * gamma[j];
}

void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = 128;
    rms_norm_kernel<<<(M + threads - 1) / threads, threads>>>(input, gamma, output, M, N, eps);
}
