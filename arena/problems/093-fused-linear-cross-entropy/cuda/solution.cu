#include <cuda_runtime.h>

// Fused linear + cross-entropy: the N x C logits matrix is never stored. A block owns 128 rows of X and a range of class tiles of 128 classes. For each
// class tile it computes the 128 x 128 logits with a register-blocked SGEMM (256 threads, 8 x 8 outputs each, the W rows play the role of B^T), and
// folds the tile straight into per-row running statistics: the running maximum m, the running sum s of exp(logit - m) (the "online softmax" update
// s = s * exp(m_old - m_new) + sum exp(z - m_new)), and the logit of the label if it falls in the tile. The tile is then forgotten.
// The class range is split over gridDim.x blocks so that small N still fills the GPU; a second kernel merges the splits' (m, s, target) triples per row
// with the same log-sum-exp merge, computes loss_i = m + log(s) - target, and averages with one atomicAdd per block.
#define BM 128
#define BN 128
#define BK 8
#define LD 132                      // padded leading dimension of the transposed shared tiles (conflict-free stores)

__device__ __forceinline__ float load_or_zero(const float* p, bool ok) { return ok ? *p : 0.0f; }

__global__ void __launch_bounds__(256) fused_pass(const float* __restrict__ X, const float* __restrict__ W, const int* __restrict__ labels,
                                                float* __restrict__ part_m, float* __restrict__ part_s, float* __restrict__ part_t,
                                                int N, int D, int C, int tiles_per_split) {
    __shared__ __align__(16) float As[BK][LD];
    __shared__ __align__(16) float Bs[BK][LD];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.y * BM;
    const int nbn = (C + BN - 1) / BN;
    const int tile_begin = blockIdx.x * tiles_per_split, tile_end = min(nbn, tile_begin + tiles_per_split);
    const bool vec = (D & 3) == 0;

    int lab[8];
    float m[8], s[8], tgt[8];
    for (int i = 0; i < 8; ++i) {
        int r = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        lab[i] = r < N ? labels[r] : -1;
        m[i] = -INFINITY; s[i] = 0.0f; tgt[i] = 0.0f;
    }
    const int ld_row = tid >> 1, ld_k = (tid & 1) * 4;          // each thread stages one float4 of X and one of W per k step

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int col0 = tile * BN;
        float acc[8][8];
        for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
        for (int k0 = 0; k0 < D; k0 += BK) {
            int gr = row0 + ld_row, gc = col0 + ld_row, gk = k0 + ld_k;
            float xa[4], wb[4];
            if (vec && gk + 3 < D) {
                float4 t4 = gr < N ? *reinterpret_cast<const float4*>(&X[(size_t)gr * D + gk]) : make_float4(0, 0, 0, 0);
                xa[0] = t4.x; xa[1] = t4.y; xa[2] = t4.z; xa[3] = t4.w;
                t4 = gc < C ? *reinterpret_cast<const float4*>(&W[(size_t)gc * D + gk]) : make_float4(0, 0, 0, 0);
                wb[0] = t4.x; wb[1] = t4.y; wb[2] = t4.z; wb[3] = t4.w;
            } else {
                for (int e = 0; e < 4; ++e) {
                    xa[e] = load_or_zero(&X[(size_t)gr * D + gk + e], gr < N && gk + e < D);
                    wb[e] = load_or_zero(&W[(size_t)gc * D + gk + e], gc < C && gk + e < D);
                }
            }
            for (int e = 0; e < 4; ++e) { As[ld_k + e][ld_row] = xa[e]; Bs[ld_k + e][ld_row] = wb[e]; }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < BK; ++k) {
                float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
                float4 a1 = *reinterpret_cast<const float4*>(&As[k][64 + ty * 4]);
                float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
                float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4]);
                float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
            __syncthreads();
        }
        // fold the tile into the running statistics (columns >= C do not exist: they count as -infinity)
        int gcol[8];
        for (int j = 0; j < 8; ++j) gcol[j] = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
        for (int i = 0; i < 8; ++i) {
            float lmax = -INFINITY;
            for (int j = 0; j < 8; ++j) {
                if (gcol[j] >= C) acc[i][j] = -INFINITY;
                else if (gcol[j] == lab[i]) tgt[i] = acc[i][j];
                lmax = fmaxf(lmax, acc[i][j]);
            }
            float mn = fmaxf(m[i], lmax);
            if (mn == -INFINITY) continue;                            // nothing valid in this thread's columns yet
            float sum = 0.0f;
            for (int j = 0; j < 8; ++j) sum += __expf(acc[i][j] - mn);
            s[i] = s[i] * __expf(m[i] - mn) + sum;
            m[i] = mn;
        }
    }
    // merge the 16 threads (tx = 0..15) that share the same rows, then write one triple per row
    for (int i = 0; i < 8; ++i) {
        float mi = m[i], si = s[i], ti = tgt[i];
        for (int o = 1; o < 16; o <<= 1) {
            float mo = __shfl_xor_sync(0xffffffffu, mi, o), so = __shfl_xor_sync(0xffffffffu, si, o);
            float mn = fmaxf(mi, mo);
            si = (mn == -INFINITY) ? 0.0f : si * __expf(mi - mn) + so * __expf(mo - mn);
            mi = mn;
            ti += __shfl_xor_sync(0xffffffffu, ti, o);
        }
        int r = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (tx == 0 && r < N) {
            size_t idx = (size_t)blockIdx.x * N + r;
            part_m[idx] = mi; part_s[idx] = si; part_t[idx] = ti;
        }
    }
}

__global__ void combine(const float* part_m, const float* part_s, const float* part_t, float* loss, int N, int splits) {
    __shared__ float red[32];
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (r < N) {
        float m = -INFINITY, s = 0.0f, t = 0.0f;
        for (int p = 0; p < splits; ++p) {
            float mp = part_m[(size_t)p * N + r], sp = part_s[(size_t)p * N + r];
            t += part_t[(size_t)p * N + r];
            float mn = fmaxf(m, mp);
            if (mn == -INFINITY) continue;
            s = s * __expf(m - mn) + sp * __expf(mp - mn);
            m = mn;
        }
        v = (m + logf(s) - t) / (float)N;
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
        atomicAdd(loss, t);
    }
}

void solve(const float* X, const float* W, const int* labels, float* loss, int N, int D, int C) {
    int nbm = (N + BM - 1) / BM, nbn = (C + BN - 1) / BN;
    int splits = (3 * 66 + nbm - 1) / nbm;                  // about 3 waves of blocks
    if (splits > nbn) splits = nbn;
    if (splits < 1) splits = 1;
    int tiles_per_split = (nbn + splits - 1) / splits;
    splits = (nbn + tiles_per_split - 1) / tiles_per_split;
    float* part;
    cudaMalloc(&part, (size_t)3 * splits * N * sizeof(float));
    float *pm = part, *ps = part + (size_t)splits * N, *pt = part + (size_t)2 * splits * N;
    cudaMemset(loss, 0, sizeof(float));
    fused_pass<<<dim3(splits, nbm), 256>>>(X, W, labels, pm, ps, pt, N, D, C, tiles_per_split);
    combine<<<(N + 255) / 256, 256>>>(pm, ps, pt, loss, N, splits);
    cudaFree(part);
}
