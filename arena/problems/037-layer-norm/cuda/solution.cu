#include <cuda_runtime.h>

#define THREADS 256

// Sum of v over the 256 threads of the block, returned to EVERY thread (via shared memory).
__device__ __forceinline__ float block_sum_all(float v, float* scratch /* [THREADS/32 + 1] */) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < THREADS / 32 ? scratch[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) scratch[THREADS / 32] = v;
    }
    __syncthreads();
    return scratch[THREADS / 32];
}

// One block per row, three passes over the row. The row is read from DRAM once; the second and third
// pass hit L1/L2. Two-pass variance: the mean first, then the centered squares (no cancellation).
__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output,
                                  int M, int N, float eps) {
    __shared__ float scratch[THREADS / 32 + 1];
    const float* x = input + (size_t)blockIdx.x * N;
    float* y = output + (size_t)blockIdx.x * N;
    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += THREADS) s += x[j];
    float mean = block_sum_all(s, scratch) / N;
    float q = 0.0f;
    for (int j = threadIdx.x; j < N; j += THREADS) { float d = x[j] - mean; q += d * d; }
    float var = block_sum_all(q, scratch) / N;
    float inv = rsqrtf(var + eps);
    for (int j = threadIdx.x; j < N; j += THREADS) y[j] = (x[j] - mean) * inv * gamma[j] + beta[j];
}

void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    layer_norm_kernel<<<M, THREADS>>>(input, gamma, beta, output, M, N, eps);
}
