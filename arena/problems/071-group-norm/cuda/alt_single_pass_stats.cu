#include <cuda_runtime.h>

#define THREADS 256

// Variant: ONE pass computes the sum and the sum of squares together (E[x^2] - E[x]^2), which saves one read of the group.
// It is exact on paper and loses all precision when |mean| >> std (the two terms are huge and nearly equal); this version
// shifts the data by the group's FIRST element before accumulating, which restores the accuracy for such data.
__global__ void group_norm(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                           float* __restrict__ y, int C, int S, int G, float eps) {
    __shared__ float sh[2][THREADS / 32];
    __shared__ float s_shift;
    const int Cg = C / G;
    const long long gs = (long long)Cg * S;
    const long long base = ((long long)(blockIdx.x / G) * C + (long long)(blockIdx.x % G) * Cg) * S;
    const int c0 = (blockIdx.x % G) * Cg;
    const float* xp = x + base;
    float* yp = y + base;
    const int t = threadIdx.x;
    if (t == 0) s_shift = xp[0];
    __syncthreads();
    const float shift = s_shift;
    float s = 0.0f, q = 0.0f;
    for (long long i = t; i < gs; i += THREADS) { float d = xp[i] - shift; s += d; q += d * d; }
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); q += __shfl_xor_sync(0xffffffffu, q, o); }
    if ((t & 31) == 0) { sh[0][t >> 5] = s; sh[1][t >> 5] = q; }
    __syncthreads();
    float ts = 0.0f, tq = 0.0f;
    for (int i = 0; i < THREADS / 32; ++i) { ts += sh[0][i]; tq += sh[1][i]; }
    float m = ts / (float)gs;                                // mean of the shifted data
    float mean = shift + m;
    float var = fmaxf(tq / (float)gs - m * m, 0.0f);
    float rstd = rsqrtf(var + eps);
    for (long long i = t; i < gs; i += THREADS) {
        int c = c0 + (int)(i / S);
        yp[i] = (xp[i] - mean) * rstd * gamma[c] + beta[c];
    }
}

void solve(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    group_norm<<<N * G, THREADS>>>(x, gamma, beta, y, C, S, G, eps);
}
