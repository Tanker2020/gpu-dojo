#include <cuda_runtime.h>

// One thread per row, three serial passes (max, sum, write). At every step the 32 threads of a warp read
// addresses N floats apart, and only M threads exist.
__global__ void log_softmax_kernel(const float* input, float* output, int M, int N) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    const float* x = input + (size_t)r * N;
    float m = x[0];
    for (int j = 1; j < N; ++j) m = fmaxf(m, x[j]);
    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += expf(x[j] - m);
    float lse = m + logf(s);
    for (int j = 0; j < N; ++j) output[(size_t)r * N + j] = x[j] - lse;
}

void solve(const float* input, float* output, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    log_softmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
