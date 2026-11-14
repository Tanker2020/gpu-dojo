#include <cuda_runtime.h>

// One thread per COLUMN: it walks down all N rows three times (sum, centered squares, write). Loads are
// coalesced across the warp, but only C threads exist: with C = 128 that is 4 warps on a 66-SM GPU, each
// one running 262,144 dependent loop iterations.
__global__ void batch_norm_kernel(const float* input, const float* gamma, const float* beta, float* output,
                                  int N, int C, float eps) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.0f;
    for (int n = 0; n < N; ++n) s += input[(size_t)n * C + c];
    float mean = s / N;
    float q = 0.0f;
    for (int n = 0; n < N; ++n) { float d = input[(size_t)n * C + c] - mean; q += d * d; }
    float scale = gamma[c] * rsqrtf(q / N + eps);
    for (int n = 0; n < N; ++n) output[(size_t)n * C + c] = (input[(size_t)n * C + c] - mean) * scale + beta[c];
}

void solve(const float* input, const float* gamma, const float* beta, float* output, int N, int C, float eps) {
    int threads = 128;
    batch_norm_kernel<<<(C + threads - 1) / threads, threads>>>(input, gamma, beta, output, N, C, eps);
}
