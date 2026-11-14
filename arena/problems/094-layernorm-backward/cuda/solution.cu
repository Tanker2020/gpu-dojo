#include <cuda_runtime.h>

// One pass over x and dy (12 bytes per element: read x, read dy, write dx). Rows are processed by GROUPS of G threads (G = 32, 64, 128 or 256; a
// block of 256 threads holds 256 / G groups, so small D still gets one warp per row and no block barrier); every thread of a group owns CPT columns
// col = t + G * c (so a warp reads consecutive columns, coalesced) and keeps x, dy for its columns in registers while the row is reduced:
// mean (two-pass: first the mean, then the sum of squared deviations, which is stable even when |mean| >> std), rstd, then the two row sums of the
// backward formula, then dx. The same threads own the same columns for every row they process, so dgamma and dbeta are accumulated in
// REGISTERS over all the rows of a persistent block, then reduced over the groups of the block through shared memory and written as one partial row
// per block. A second tiny kernel adds the partial rows (deterministic, no atomics).
template <int G>
__device__ __forceinline__ float group_sum(float v, float* r, int rg, int tid) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (G == 32) return v;
    constexpr int WPG = G / 32;
    if ((tid & 31) == 0) r[rg * WPG + ((tid % G) >> 5)] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < WPG; ++w) t += r[rg * WPG + w];
    return t;
}

template <int G, int CPT>
__global__ void __launch_bounds__(256) ln_bwd_rows(const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ gamma,
                                                 float* __restrict__ dx, float* __restrict__ part_g, float* __restrict__ part_b,
                                                 int N, int D, float eps) {
    constexpr int RPB = 256 / G;
    __shared__ float red[4][8];
    __shared__ float sacc[2][RPB * G * CPT];
    const int tid = threadIdx.x, rg = tid / G, t = tid % G;
    float gam[CPT], dg[CPT], db[CPT];
    for (int c = 0; c < CPT; ++c) {
        int col = t + G * c;
        gam[c] = col < D ? gamma[col] : 0.f;
        dg[c] = 0.f; db[c] = 0.f;
    }
    for (int base = blockIdx.x * RPB; base < N; base += gridDim.x * RPB) {       // the loop count is the same for every thread of the block
        const int row = base + rg;
        const bool rv = row < N;
        float xv[CPT], dv[CPT];
        for (int c = 0; c < CPT; ++c) {
            int col = t + G * c;
            bool ok = rv && col < D;
            xv[c] = ok ? x[(size_t)row * D + col] : 0.f;
            dv[c] = ok ? dy[(size_t)row * D + col] : 0.f;
        }
        float s = 0.f;
        for (int c = 0; c < CPT; ++c) s += xv[c];
        const float mean = group_sum<G>(s, red[0], rg, tid) / D;
        float q = 0.f;
        for (int c = 0; c < CPT; ++c) if (t + G * c < D) { float d = xv[c] - mean; q += d * d; }
        const float rstd = rsqrtf(group_sum<G>(q, red[1], rg, tid) / D + eps);
        float a = 0.f, b = 0.f;
        for (int c = 0; c < CPT; ++c) if (t + G * c < D) {
            float g = dv[c] * gam[c];
            a += g;
            b += g * (xv[c] - mean) * rstd;
        }
        a = group_sum<G>(a, red[2], rg, tid) / D;
        b = group_sum<G>(b, red[3], rg, tid) / D;
        for (int c = 0; c < CPT; ++c) {
            int col = t + G * c;
            if (rv && col < D) {
                float xh = (xv[c] - mean) * rstd;
                float g = dv[c] * gam[c];
                dx[(size_t)row * D + col] = rstd * (g - a - xh * b);
                dg[c] += dv[c] * xh;
                db[c] += dv[c];
            }
        }
    }
    for (int c = 0; c < CPT; ++c) {
        sacc[0][rg * G * CPT + t + G * c] = dg[c];
        sacc[1][rg * G * CPT + t + G * c] = db[c];
    }
    __syncthreads();
    for (int col = tid; col < D; col += 256) {
        float sg = 0.f, sb = 0.f;
        for (int r = 0; r < RPB; ++r) { sg += sacc[0][r * G * CPT + col]; sb += sacc[1][r * G * CPT + col]; }
        part_g[(size_t)blockIdx.x * D + col] = sg;
        part_b[(size_t)blockIdx.x * D + col] = sb;
    }
}

__global__ void reduce_partials(const float* part_g, const float* part_b, float* dgamma, float* dbeta, int P, int D) {
    __shared__ float sg[8][32], sb[8][32];
    int col = blockIdx.x * 32 + threadIdx.x;
    float g = 0.f, b = 0.f;
    if (col < D)
        for (int p = threadIdx.y; p < P; p += 8) { g += part_g[(size_t)p * D + col]; b += part_b[(size_t)p * D + col]; }
    sg[threadIdx.y][threadIdx.x] = g;
    sb[threadIdx.y][threadIdx.x] = b;
    __syncthreads();
    if (threadIdx.y == 0 && col < D) {
        float tg = 0.f, tb = 0.f;
        for (int y = 0; y < 8; ++y) { tg += sg[y][threadIdx.x]; tb += sb[y][threadIdx.x]; }
        dgamma[col] = tg;
        dbeta[col] = tb;
    }
}

template <int G, int CPT>
static void launch(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    constexpr int RPB = 256 / G;
    int blocks = (N + RPB - 1) / RPB;
    if (blocks > 66 * 8) blocks = 66 * 8;
    float* part;
    cudaMalloc(&part, (size_t)2 * blocks * D * sizeof(float));
    float *pg = part, *pb = part + (size_t)blocks * D;
    ln_bwd_rows<G, CPT><<<blocks, 256>>>(dy, x, gamma, dx, pg, pb, N, D, eps);
    reduce_partials<<<(D + 31) / 32, dim3(32, 8)>>>(pg, pb, dgamma, dbeta, blocks, D);
    cudaFree(part);
}

void solve(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    if (D <= 128) launch<32, 4>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
    else if (D <= 256) launch<64, 4>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
    else if (D <= 512) launch<128, 4>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
    else if (D <= 1024) launch<256, 4>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
    else launch<256, 16>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
}
