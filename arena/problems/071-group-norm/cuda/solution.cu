#include <cuda_runtime.h>

#define THREADS 256

__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < THREADS / 32; ++i) r += sh[i];       // every thread sums the 8 warp totals: no second barrier needed after
    __syncthreads();                                         // sh is reused by the next call
    return r;
}

// One 256-thread block per (sample, group). The group is a CONTIGUOUS run of gs = (C / G) * S floats, so the blocks read
// perfectly coalesced memory. Three passes over the run (the run stays in L1/L2 after the first one):
//   1. mean;  2. variance as the mean of (x - mean)^2  (two-pass: stable even when |mean| >> std);  3. normalize.
// float4 accesses are used when gs is a multiple of 4 (then every group starts 16-byte aligned).
__global__ void group_norm(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                           float* __restrict__ y, int C, int S, int G, float eps) {
    __shared__ float sh[THREADS / 32];
    const int Cg = C / G;
    const long long gs = (long long)Cg * S;
    const long long base = ((long long)(blockIdx.x / G) * C + (long long)(blockIdx.x % G) * Cg) * S;
    const int c0 = (blockIdx.x % G) * Cg;
    const float* xp = x + base;
    float* yp = y + base;
    const bool vec = (gs & 3) == 0;
    const int t = threadIdx.x;

    float s = 0.0f;
    if (vec) {
        for (long long i = (long long)t * 4; i < gs; i += THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(xp + i);
            s += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (long long i = t; i < gs; i += THREADS) s += xp[i];
    }
    const float mean = block_sum(s, sh) / (float)gs;

    float q = 0.0f;
    if (vec) {
        for (long long i = (long long)t * 4; i < gs; i += THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(xp + i);
            float a = v.x - mean, b = v.y - mean, c = v.z - mean, d = v.w - mean;
            q += (a * a + b * b) + (c * c + d * d);
        }
    } else {
        for (long long i = t; i < gs; i += THREADS) { float d = xp[i] - mean; q += d * d; }
    }
    const float rstd = rsqrtf(block_sum(q, sh) / (float)gs + eps);

    if (vec) {
        for (long long i = (long long)t * 4; i < gs; i += THREADS * 4) {
            float4 v = *reinterpret_cast<const float4*>(xp + i);
            int ca = c0 + (int)(i / S), cd = c0 + (int)((i + 3) / S);
            float4 o;
            if (ca == cd) {
                float g = gamma[ca] * rstd, bt = beta[ca];
                o = make_float4((v.x - mean) * g + bt, (v.y - mean) * g + bt, (v.z - mean) * g + bt, (v.w - mean) * g + bt);
            } else {
                int cb = c0 + (int)((i + 1) / S), cc = c0 + (int)((i + 2) / S);
                o = make_float4((v.x - mean) * rstd * gamma[ca] + beta[ca], (v.y - mean) * rstd * gamma[cb] + beta[cb],
                                (v.z - mean) * rstd * gamma[cc] + beta[cc], (v.w - mean) * rstd * gamma[cd] + beta[cd]);
            }
            *reinterpret_cast<float4*>(yp + i) = o;
        }
    } else {
        for (long long i = t; i < gs; i += THREADS) {
            int c = c0 + (int)(i / S);
            yp[i] = (xp[i] - mean) * rstd * gamma[c] + beta[c];
        }
    }
}

void solve(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    group_norm<<<N * G, THREADS>>>(x, gamma, beta, y, C, S, G, eps);
}
