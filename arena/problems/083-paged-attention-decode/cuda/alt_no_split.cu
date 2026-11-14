#include <cuda_runtime.h>
#include <math.h>

// The same fused kernel as solution.cu, but WITHOUT splitting a sequence over several blocks: one block per (sequence, head).
// With B * H blocks this is fine for a big batch and starves the GPU for a few long sequences.
//   * one block per (sequence, head);
//   * inside a block, tiles of 64 tokens: scores (8 lanes per token), one online-softmax update per tile, weighted sum of V
//     (one thread per output dimension);
//   * a second kernel merges the splits: rescale every partial result by exp(m_split - m_max) and add.
// Scores are kept in the base-2 domain (the query is pre-multiplied by log2(e) / sqrt(d)) so the exponentials are exp2f.
#define THREADS 128
#define TT 64                                   // tokens per tile
#define LANES 8                                 // lanes that share one token's dot product

__global__ void __launch_bounds__(THREADS)
attn_split(const float* __restrict__ Q, const float* __restrict__ Kc, const float* __restrict__ Vc,
           const int* __restrict__ bt, const int* __restrict__ lens, float* __restrict__ pm, float* __restrict__ pl,
           float* __restrict__ pacc, int H, int d, int ps, int max_pages, int pages_per_split, int S) {
    __shared__ float q[128];
    __shared__ float sc[TT];
    __shared__ float red[THREADS];
    const int tid = threadIdx.x;
    const int split = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int len = lens[b];
    const int npg = (len + ps - 1) / ps;
    const int p0 = split * pages_per_split, p1 = min(npg, p0 + pages_per_split);
    const size_t out_idx = (size_t)bh * S + split;
    if (p0 >= p1) {                              // this split has no tokens: neutral element for the merge
        if (tid == 0) { pm[out_idx] = -INFINITY; pl[out_idx] = 0.f; }
        return;
    }
    const int t0 = p0 * ps, t1 = min(len, p1 * ps);
    const float qs = 1.4426950408889634f * rsqrtf((float)d);
    if (tid < d) q[tid] = Q[(size_t)bh * d + tid] * qs;
    __syncthreads();

    const int g = tid % LANES, tok_in = tid / LANES;            // 16 tokens at a time
    const int ngrp = max(1, THREADS / d);                       // threads per output dim for the V sum
    const int dim = tid % d, grp = tid / d;
    const int* my_bt = bt + (size_t)b * max_pages;
    float m = -INFINITY, l = 0.f, acc = 0.f;

    for (int ts = t0; ts < t1; ts += TT) {
        // 1. scores of up to TT tokens
        for (int i = tok_in; i < TT; i += THREADS / LANES) {
            int t = ts + i;
            float dot = 0.f;
            if (t < t1) {
                const float* k = Kc + (((size_t)my_bt[t / ps] * ps + t % ps) * H + h) * d;
                for (int j = g; j < d; j += LANES) dot = fmaf(q[j], k[j], dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (g == 0) sc[i] = (t < t1) ? dot : -INFINITY;
        }
        __syncthreads();
        // 2. online softmax update (every thread keeps its own copy of m and l; all copies are identical)
        float tm = -INFINITY;
        for (int i = 0; i < TT; ++i) tm = fmaxf(tm, sc[i]);
        float mn = fmaxf(m, tm);
        float corr = exp2f(m - mn);              // m = -inf at the first tile: exp2(-inf) = 0
        __syncthreads();
        if (tid < TT) sc[tid] = exp2f(sc[tid] - mn);
        __syncthreads();
        float ps_sum = 0.f;
        for (int i = 0; i < TT; ++i) ps_sum += sc[i];
        l = l * corr + ps_sum;
        m = mn;
        // 3. acc = acc * corr + sum_t p_t * v_t[dim]
        acc *= corr;
        if (grp < ngrp) {
            #pragma unroll 4
            for (int i = grp; i < TT; i += ngrp) {
                int t = ts + i;
                if (t < t1) {
                    const float* v = Vc + (((size_t)my_bt[t / ps] * ps + t % ps) * H + h) * d;
                    acc = fmaf(sc[i], v[dim], acc);
                }
            }
        }
        __syncthreads();
    }
    // combine the ngrp partial sums of every dimension
    red[tid] = acc;
    __syncthreads();
    if (tid < d) {
        float s = 0.f;
        for (int k = 0; k < ngrp; ++k) s += red[k * d + tid];
        pacc[out_idx * d + tid] = s;
    }
    if (tid == 0) { pm[out_idx] = m; pl[out_idx] = l; }
}

__global__ void merge_splits(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                             float* __restrict__ out, int d, int S) {
    const int bh = blockIdx.x, e = threadIdx.x;
    if (e >= d) return;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(size_t)bh * S + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < S; ++s) {
        size_t i = (size_t)bh * S + s;
        if (pl[i] == 0.f) continue;
        float w = exp2f(pm[i] - M);
        L = fmaf(pl[i], w, L);
        A = fmaf(pacc[i * d + e], w, A);
    }
    out[(size_t)bh * d + e] = A / L;
}

void solve(const float* Q, const float* K_cache, const float* V_cache, const int* block_table, const int* seq_lens,
           float* output, int B, int H, int d, int page_size, int max_pages, int num_pages) {
    static void* scratch = nullptr;
    static size_t cap = 0;
    int bh = B * H;
    int S = 1;                                  // one block per (sequence, head): no split
    if (S > max_pages) S = max_pages;
    if (S < 1) S = 1;
    int pps = (max_pages + S - 1) / S;
    S = (max_pages + pps - 1) / pps;
    size_t need = (size_t)bh * S * (2 + d) * sizeof(float);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    float* pm = static_cast<float*>(scratch);
    float* pl = pm + (size_t)bh * S;
    float* pacc = pl + (size_t)bh * S;
    attn_split<<<dim3(S, bh), THREADS>>>(Q, K_cache, V_cache, block_table, seq_lens, pm, pl, pacc, H, d, page_size, max_pages, pps, S);
    merge_splits<<<bh, 128>>>(pm, pl, pacc, output, d, S);
}
