#include <cuda_runtime.h>

#define THREADS 256

// One 256-thread block per row. Pass 1: every thread sums x^2 over a strided slice; warp shuffles and an
// 8-entry shared array give the row total. Pass 2 re-reads the row (L1/L2 hit) and writes the outputs.
__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float factor;
    const float* x = input + (size_t)blockIdx.x * N;
    float* y = output + (size_t)blockIdx.x * N;
    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += THREADS) s += x[j] * x[j];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = lane < THREADS / 32 ? warp_sums[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) factor = rsqrtf(s / N + eps);
    }
    __syncthreads();
    float f = factor;
    for (int j = threadIdx.x; j < N; j += THREADS) y[j] = x[j] * f * gamma[j];
}

void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    rms_norm_kernel<<<M, THREADS>>>(input, gamma, output, M, N, eps);
}
