#include <cuda_runtime.h>
#include <cstdint>

#define THREADS 256

// One 256-thread block per row. Pass 1 finds the row's absmax (float4 loads when N is a multiple of 4), pass 2 re-reads
// the row (it is still in L1/L2) and writes the int8 values four at a time as one 32-bit store.
__global__ void quantize_rows(const float* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ scale, int N) {
    __shared__ float warp_max[THREADS / 32];
    __shared__ float s_scale;
    const float* x = X + (size_t)blockIdx.x * N;
    int8_t* q = Q + (size_t)blockIdx.x * N;
    const bool vec = (N & 3) == 0;
    int t = threadIdx.x;

    float amax = 0.0f;
    if (vec) {
        for (int j = t * 4; j < N; j += THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(x + j);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int j = t; j < N; j += THREADS) amax = fmaxf(amax, fabsf(x[j]));
    }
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

    if (vec) {
        for (int j = t * 4; j < N; j += THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(x + j);
            int a = s == 0.0f ? 0 : (int)rintf(v.x / s);
            int b = s == 0.0f ? 0 : (int)rintf(v.y / s);
            int c = s == 0.0f ? 0 : (int)rintf(v.z / s);
            int d = s == 0.0f ? 0 : (int)rintf(v.w / s);
            a = max(-127, min(127, a)); b = max(-127, min(127, b)); c = max(-127, min(127, c)); d = max(-127, min(127, d));
            unsigned int packed = (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((unsigned)(d & 0xff) << 24);
            *reinterpret_cast<unsigned int*>(q + j) = packed;
        }
    } else {
        for (int j = t; j < N; j += THREADS) {
            int a = s == 0.0f ? 0 : (int)rintf(x[j] / s);
            q[j] = (int8_t)max(-127, min(127, a));
        }
    }
}

void solve(const float* X, int8_t* Q, float* scale, int M, int N) {
    quantize_rows<<<M, THREADS>>>(X, Q, scale, N);
}
