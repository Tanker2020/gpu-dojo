#include <cuda_runtime.h>

#define THREADS 256

// One block per row, ONE kernel. Pass 1 reads x and residual once, writes sum_out and accumulates sum^2; pass 2 re-reads the
// row of sum_out we just wrote (it is still in L1/L2) and writes out. DRAM traffic is the minimum, 16 bytes per element
// (read x, read residual, write sum, write out); the unfused version needs 20.
__global__ void fused_add_rmsnorm(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ w,
                                  float* __restrict__ sum_out, float* __restrict__ out, int N, float eps) {
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float s_factor;
    const size_t base = (size_t)blockIdx.x * N;
    const float* xp = x + base;
    const float* rp = res + base;
    float* sp = sum_out + base;
    float* op = out + base;
    const bool vec = (N & 3) == 0;
    const int t = threadIdx.x;

    float acc = 0.0f;
    if (vec) {
        for (int j = t * 4; j < N; j += THREADS * 4) {
            float4 a = *reinterpret_cast<const float4*>(xp + j), b = *reinterpret_cast<const float4*>(rp + j);
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            *reinterpret_cast<float4*>(sp + j) = s;
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    } else {
        for (int j = t; j < N; j += THREADS) { float s = xp[j] + rp[j]; sp[j] = s; acc += s * s; }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((t & 31) == 0) warp_sums[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < THREADS / 32; ++i) tot += warp_sums[i];
        s_factor = rsqrtf(tot / (float)N + eps);
    }
    __syncthreads();
    const float f = s_factor;
    if (vec) {
        for (int j = t * 4; j < N; j += THREADS * 4) {
            float4 s = *reinterpret_cast<const float4*>(sp + j), g = *reinterpret_cast<const float4*>(w + j);
            *reinterpret_cast<float4*>(op + j) = make_float4(s.x * f * g.x, s.y * f * g.y, s.z * f * g.z, s.w * f * g.w);
        }
    } else {
        for (int j = t; j < N; j += THREADS) op[j] = sp[j] * f * w[j];
    }
}

void solve(const float* x, const float* residual, const float* weight, float* sum_out, float* out, int M, int N, float eps) {
    fused_add_rmsnorm<<<M, THREADS>>>(x, residual, weight, sum_out, out, N, eps);
}
