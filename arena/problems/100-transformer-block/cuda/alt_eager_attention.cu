#include <cuda_runtime.h>
#include <math.h>

// Good GEMMs and fused epilogues (as in solution.cu), but the attention is the eager version: the scores of all heads are written to a
// H x S x S matrix in global memory, a row softmax runs over it, and a third kernel multiplies by V.  Everything else is unchanged.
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

// ---- eager attention (materialized scores) --------------------------------------------------------------------------------------
__global__ void scores_kernel(const float* __restrict__ Q, const float* __restrict__ K, float* __restrict__ P, int S, int D, int dh, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, h = blockIdx.z;
    if (i >= S || j >= S) return;
    float a = 0.f;
    for (int c = 0; c < dh; ++c) a += Q[(size_t)i * D + h * dh + c] * K[(size_t)j * D + h * dh + c];
    P[((size_t)h * S + i) * S + j] = a * scale;
}
__global__ void softmax_kernel(float* __restrict__ P, int S) {      // one block per (row, head); causal: only j <= i
    __shared__ float red[256];
    float* row = P + ((size_t)blockIdx.y * S + blockIdx.x) * S;
    const int n = blockIdx.x + 1;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, row[j]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    mx = red[0];
    __syncthreads();
    float z = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = expf(row[j] - mx); row[j] = e; z += e; }
    red[threadIdx.x] = z;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    z = red[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] /= z;
}
__global__ void pv_kernel(const float* __restrict__ P, const float* __restrict__ V, float* __restrict__ O, int S, int D, int dh) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, h = blockIdx.z;
    if (i >= S || c >= dh) return;
    float a = 0.f;
    for (int j = 0; j <= i; ++j) a += P[((size_t)h * S + i) * S + j] * V[(size_t)j * D + h * dh + c];
    O[(size_t)i * D + h * dh + c] = a;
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
    float* P;
    cudaMalloc(&P, (size_t)H * S * S * sizeof(float));
    scores_kernel<<<dim3((S + 15) / 16, (S + 15) / 16, H), dim3(16, 16)>>>(q, k, P, S, D, dh, 1.0f / sqrtf((float)dh));
    softmax_kernel<<<dim3(S, H), 256>>>(P, S);
    pv_kernel<<<dim3((dh + 15) / 16, (S + 15) / 16, H), dim3(16, 16)>>>(P, v, a, S, D, dh);
    cudaFree(P);
    gemm<1>(a, Wo, x2, x, S, D, D);
    ln_kernel<<<(S + 7) / 8, 256>>>(x2, ln2_g, ln2_b, h2, S, D);
    gemm<2>(h2, W1, m, nullptr, S, F, D);
    gemm<1>(m, W2, out, x2, S, D, F);
    cudaFree(buf);
}
