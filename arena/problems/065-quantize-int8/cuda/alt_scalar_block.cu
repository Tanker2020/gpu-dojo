#include <cuda_runtime.h>
#include <cstdint>

#define THREADS 256

// The same block-per-row structure, but with plain scalar loads and one byte stored per thread. Works for every N.
__global__ void quantize_rows(const float* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ scale, int N) {
    __shared__ float warp_max[THREADS / 32];
    __shared__ float s_scale;
    const float* x = X + (size_t)blockIdx.x * N;
    int t = threadIdx.x;
    float amax = 0.0f;
    for (int j = t; j < N; j += THREADS) amax = fmaxf(amax, fabsf(x[j]));
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((t & 31) == 0) warp_max[t >> 5] = amax;
    __syncthreads();
    if (t < 32) {
        float m = t < THREADS / 32 ? warp_max[t] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (t == 0) { s_scale = m / 127.0f; scale[blockIdx.x] = s_scale; }
    }
    __syncthreads();
    const float s = s_scale;
    for (int j = t; j < N; j += THREADS) {
        int a = s == 0.0f ? 0 : (int)rintf(x[j] / s);
        Q[(size_t)blockIdx.x * N + j] = (int8_t)max(-127, min(127, a));
    }
}

void solve(const float* X, int8_t* Q, float* scale, int M, int N) {
    quantize_rows<<<M, THREADS>>>(X, Q, scale, N);
}
