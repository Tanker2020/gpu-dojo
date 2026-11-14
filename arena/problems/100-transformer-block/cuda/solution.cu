#include <cuda_runtime.h>
#include <math.h>

// A decoder block as 7 launches, built from pieces used elsewhere in this bank:
//   ln_kernel      one warp per row, row in registers, two-pass variance                         (LayerNorm)
//   sgemm<EPI>     register-blocked SGEMM (128 x 128 tile, 8 x 8 per thread); the epilogue fuses the residual add or the GELU, and grid.z runs
//                  the three Q/K/V projections in one launch                                      (GEMM)
//   attn_kernel    causal multi-head attention with the online softmax: scores never leave the chip (Flash Attention)
// Launch order: LN1 -> QKV gemm -> attention -> Wo gemm (+x) -> LN2 -> W1 gemm (GELU) -> W2 gemm (+x2).  Constraints used by the kernels: D <= 512,
// dh = D / H <= 64.
#define BMM 128
#define BNN 128
#define BKK 8
#define APAD 4
#define TB 64

__global__ void ln_kernel(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b, float* __restrict__ out, int S, int D) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= S) return;
    float v[16], s = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) { const int c = lane + 32 * k; v[k] = c < D ? x[(size_t)row * D + c] : 0.f; s += v[k]; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / D;
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) { const int c = lane + 32 * k; if (c < D) { const float d = v[k] - mean; q += d * d; } }
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rstd = rsqrtf(q / D + 1e-5f);
#pragma unroll
    for (int k = 0; k < 16; ++k) { const int c = lane + 32 * k; if (c < D) out[(size_t)row * D + c] = (v[k] - mean) * rstd * g[c] + b[c]; }
}

struct Gemm3 { const float* B[3]; float* C[3]; };

template <int EPI>   // 0: C = AB   1: C = AB + R   2: C = gelu(AB)
__global__ void __launch_bounds__(256) sgemm(const float* __restrict__ A, Gemm3 g, const float* __restrict__ R, int M, int N, int K) {
    __shared__ __align__(16) float As[BKK][BMM + APAD];
    __shared__ __align__(16) float Bs[BKK][BNN];
    const float* __restrict__ B = g.B[blockIdx.z];
    float* __restrict__ C = g.C[blockIdx.z];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.y * BMM, col0 = blockIdx.x * BNN;
    float acc[8][8];
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const int a_k = tid & 7, a_m = tid >> 3, b_n = tid & 127, b_k = tid >> 7;
    for (int k0 = 0; k0 < K; k0 += BKK) {
        for (int r = 0; r < 4; ++r) {
            const int gm = row0 + a_m + 32 * r, gk = k0 + a_k;
            As[a_k][a_m + 32 * r] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int r = 0; r < 4; ++r) {
            const int gk = k0 + b_k + 2 * r, gn = col0 + b_n;
            Bs[b_k + 2 * r][b_n] = (gk < K && gn < N) ? B[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BKK; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][64 + ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; ++i) {
        const int gm = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (gm >= M) continue;
        for (int j = 0; j < 8; ++j) {
            const int gn = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
            if (gn >= N) continue;
            float v = acc[i][j];
            if (EPI == 1) v += R[(size_t)gm * N + gn];
            if (EPI == 2) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            C[(size_t)gm * N + gn] = v;
        }
    }
}

// ---- causal attention, one block per (64 queries, head), keys in tiles of 64, online softmax --------------------------------------------
__device__ __forceinline__ void load_t(float* dst, const float* __restrict__ src, int r0, int rows, int ld, int col0, int dd, int tid) {
    const int r = tid & 63;
    for (int c = tid >> 6; c < 64; c += 4) dst[c * TB + r] = (r0 + r < rows && c < dd) ? src[(size_t)(r0 + r) * ld + col0 + c] : 0.f;
}

__global__ void __launch_bounds__(256, 2) attn_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
                                                      int S, int D, int dh, float sl2) {
    extern __shared__ __align__(16) float smem[];
    float* Qt = smem;                 // [feature][query]
    float* Kt = Qt + TB * TB;         // [feature][key], later Pt [key][query]
    float* Vs = Kt + TB * TB;         // [key][feature]
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int col0 = blockIdx.y * dh;
    const int q0 = (gridDim.x - 1 - blockIdx.x) * TB;          // longest blocks first
    load_t(Qt, Q, q0, S, D, col0, dh, tid);
    float acc[4][4], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY; l[i] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
    }
    const int jend = min(S, q0 + TB);
    for (int j0 = 0; j0 < jend; j0 += TB) {
        __syncthreads();
        load_t(Kt, K, j0, S, D, col0, dh, tid);
        for (int idx = tid; idx < TB * TB; idx += 256) {
            const int jj = idx >> 6, c = idx & 63;
            Vs[idx] = (j0 + jj < S && c < dh) ? V[(size_t)(j0 + jj) * D + col0 + c] : 0.f;
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) sc[i][c] = 0.f;
#pragma unroll 4
        for (int k = 0; k < dh; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(Qt + k * TB + 4 * ty);
            const float4 b = *reinterpret_cast<const float4*>(Kt + k * TB + 4 * tx);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) sc[i][c] = fmaf(av[i], bv[c], sc[i][c]);
        }
        float corr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qi = q0 + 4 * ty + i;
            float mt = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int j = j0 + 4 * tx + c;
                sc[i][c] = (j < S && j <= qi) ? sc[i][c] * sl2 : -INFINITY;         // causal mask: key j is visible to query qi iff j <= qi
                mt = fmaxf(mt, sc[i][c]);
            }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 8));
            const float mn = fmaxf(m[i], mt);
            corr[i] = exp2f(m[i] - mn);
            float ps = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) { sc[i][c] = exp2f(sc[i][c] - mn); ps += sc[i][c]; }
            l[i] = l[i] * corr[i] + ps;
            m[i] = mn;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float4*>(Kt + (4 * tx + c) * TB + 4 * ty) = make_float4(sc[0][c], sc[1][c], sc[2][c], sc[3][c]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][c] *= corr[i];
#pragma unroll 4
        for (int j = 0; j < TB; ++j) {
            const float4 p = *reinterpret_cast<const float4*>(Kt + j * TB + 4 * ty);
            const float4 v = *reinterpret_cast<const float4*>(Vs + j * TB + 4 * tx);
            const float pv[4] = {p.x, p.y, p.z, p.w}, vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][c] = fmaf(pv[i], vv[c], acc[i][c]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ls = l[i];
        ls += __shfl_xor_sync(0xffffffffu, ls, 1);
        ls += __shfl_xor_sync(0xffffffffu, ls, 2);
        ls += __shfl_xor_sync(0xffffffffu, ls, 4);
        ls += __shfl_xor_sync(0xffffffffu, ls, 8);
        const int qi = q0 + 4 * ty + i;
        if (qi < S) {
            const float inv = 1.f / ls;
#pragma unroll
            for (int c = 0; c < 4; ++c) if (4 * tx + c < dh) O[(size_t)qi * D + col0 + 4 * tx + c] = acc[i][c] * inv;
        }
    }
}

template <int EPI>
static void gemm(const float* A, const float* B, float* C, const float* R, int M, int N, int K) {
    Gemm3 g = {{B, B, B}, {C, C, C}};
    sgemm<EPI><<<dim3((N + BNN - 1) / BNN, (M + BMM - 1) / BMM, 1), 256>>>(A, g, R, M, N, K);
}

void solve(const float* x, const float* ln1_g, const float* ln1_b, const float* Wq, const float* Wk, const float* Wv, const float* Wo,
           const float* ln2_g, const float* ln2_b, const float* W1, const float* W2, float* out, int S, int D, int H, int F) {
    const size_t sd = (size_t)S * D;
    float* buf;
    cudaMalloc(&buf, (7 * sd + (size_t)S * F) * sizeof(float));
    float *h1 = buf, *q = h1 + sd, *k = q + sd, *v = k + sd, *a = v + sd, *x2 = a + sd, *h2 = x2 + sd, *m = h2 + sd;
    const int dh = D / H;
    ln_kernel<<<(S + 7) / 8, 256>>>(x, ln1_g, ln1_b, h1, S, D);
    Gemm3 qkv = {{Wq, Wk, Wv}, {q, k, v}};
    sgemm<0><<<dim3((D + BNN - 1) / BNN, (S + BMM - 1) / BMM, 3), 256>>>(h1, qkv, nullptr, S, D, D);
    static bool configured = false;
    const size_t smem = 3 * TB * TB * sizeof(float);
    if (!configured) { cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); configured = true; }
    attn_kernel<<<dim3((S + TB - 1) / TB, H), 256, smem>>>(q, k, v, a, S, D, dh, 1.4426950408889634f / sqrtf((float)dh));
    gemm<1>(a, Wo, x2, x, S, D, D);
    ln_kernel<<<(S + 7) / 8, 256>>>(x2, ln2_g, ln2_b, h2, S, D);
    gemm<2>(h2, W1, m, nullptr, S, F, D);
    gemm<1>(m, W2, out, x2, S, D, F);
    cudaFree(buf);
}
