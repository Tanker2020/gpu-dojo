#include <cuda_runtime.h>

// Alternative: one WARP per row (8 rows per 256-thread block). The row total needs only shuffles:
// no shared memory and no __syncthreads(). Good when rows are short (N <= a few thousand) because the
// block-level synchronization of the one-block-per-row kernel disappears.
__global__ void rms_norm_warp(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;                        // whole warps exit together
    const float* x = input + (size_t)row * N;
    float* y = output + (size_t)row * N;
    float s = 0.0f;
    for (int j = lane; j < N; j += 32) s += x[j] * x[j];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);   // butterfly: every lane gets the total
    float f = rsqrtf(s / N + eps);
    for (int j = lane; j < N; j += 32) y[j] = x[j] * f * gamma[j];
}

void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    rms_norm_warp<<<(M + 7) / 8, 256>>>(input, gamma, output, M, N, eps);
}
