#include <cuda_runtime.h>
#include <math.h>

// ALTERNATIVE: the same kernel as solution.cu with the split-K heuristic switched off: decoding (Sq = 1) launches only
// B * Hkv blocks, each streaming the whole key range.
// Grouped-query attention, fused with an online softmax.  The g = Hq/Hkv query heads that share one key/value head
// are stored one after the other in Q and in the output, so for a fixed (batch, kv head) the queries of the whole group
// form ONE contiguous matrix of g*Sq rows: row rr belongs to head (kv head)*g + rr / Sq and is query rr % Sq of it.
// A block takes 32 consecutive such rows, so every K/V tile that is loaded into shared memory is used by all the heads of
// the group (and, for a decode step with Sq = 1, the g heads fill the otherwise empty rows of the block).
// Causal mask aligned to the end: query i sees keys 0 .. Skv - Sq + i; a block stops its key loop at the last key
// its latest query can see.
// Decoding (Sq = 1) has only B * Hkv blocks' worth of rows, far fewer than the 66 SMs can use, so the key range is split
// over blockIdx.z ("split-K", as in FlashDecoding): each split writes an unnormalized partial (m, l, acc) and a second
// kernel merges the partials with the same rescaling as the online softmax.  With enough rows, nsplit = 1 and the
// kernel writes the final result directly.
#define BM 32
#define BN 16
#define NT 256
#define MAXD 128

__global__ void gqa_kernel(const float* Qg, const float* Kg, const float* Vg, float* Og, int Hq, int Hkv, int Sq,
                           int Skv, int d, float scale_log2, int per, int nsplit, float* part_o,
                           float* part_m, float* part_l) {
    const int g = Hq / Hkv;
    const int b = blockIdx.y / Hkv, kh = blockIdx.y % Hkv;
    const int rows = g * Sq;                                    // rows of the group's query matrix
    const float* Q = Qg + ((size_t)b * Hq + (size_t)kh * g) * Sq * d;
    float* O = Og + ((size_t)b * Hq + (size_t)kh * g) * Sq * d;
    const float* K = Kg + ((size_t)b * Hkv + kh) * Skv * d;
    const float* V = Vg + ((size_t)b * Hkv + kh) * Skv * d;
    extern __shared__ float smem[];
    const int ldq = d + 1;
    float* Qs = smem;                      // BM x ldq
    float* Ks = Qs + BM * ldq;             // BN x ldq
    float* Vs = Ks + BN * ldq;             // BN x d
    float* Ps = Vs + BN * d;               // BM x (BN + 1)

    const int tid = threadIdx.x, r = tid >> 3, c4 = tid & 7;
    const int q0 = blockIdx.x * BM;
    const int rr = q0 + r;                               // this thread's row of the group matrix
    const int lim = Skv - Sq + (rr % Sq);               // last key this row may see (valid rows only)

    for (int idx = tid; idx < BM * d; idx += NT) {
        int rw = idx / d, kk = idx % d;
        Qs[rw * ldq + kk] = (q0 + rw < rows) ? Q[(size_t)(q0 + rw) * d + kk] : 0.f;
    }

    float acc[MAXD / 8];
    #pragma unroll
    for (int t = 0; t < MAXD / 8; ++t) acc[t] = 0.f;
    float m = -INFINITY, l = 0.f;

    const int rlast = min(rows, q0 + BM) - 1;                  // last valid row of the block
    const int imax = (q0 / Sq == rlast / Sq) ? rlast % Sq : Sq - 1;   // its latest query index
    const int jend = min(Skv, Skv - Sq + imax + 1);          // later keys are in the future of every row of the block
    const int kbeg = blockIdx.z * per, kend = min(jend, kbeg + per);
    for (int j0 = kbeg; j0 < kend; j0 += BN) {
        __syncthreads();
        for (int idx = tid; idx < BN * d; idx += NT) {
            int jj = idx / d, kk = idx % d;
            bool ok = j0 + jj < Skv;
            Ks[jj * ldq + kk] = ok ? K[(size_t)(j0 + jj) * d + kk] : 0.f;
            Vs[jj * d + kk] = ok ? V[(size_t)(j0 + jj) * d + kk] : 0.f;
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f;
        for (int kk = 0; kk < d; ++kk) {
            float q = Qs[r * ldq + kk];
            s0 += q * Ks[c4 * ldq + kk];
            s1 += q * Ks[(c4 + 8) * ldq + kk];
        }
        // causal mask aligned to the end of the keys: j <= Skv - Sq + i (also removes keys >= Skv for valid rows)
        s0 = (j0 + c4 <= lim) ? s0 * scale_log2 : -INFINITY;
        s1 = (j0 + c4 + 8 <= lim) ? s1 * scale_log2 : -INFINITY;

        float mt = fmaxf(s0, s1);
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
        float m_new = fmaxf(m, mt);
        // keys are visited from 0 upward, so for a valid row m is finite after the first tile; for rows that
        // are still all -inf (padding rows past S) avoid inf - inf = NaN
        float corr = (m_new == -INFINITY) ? 1.f : exp2f(m - m_new);
        float p0 = (m_new == -INFINITY) ? 0.f : exp2f(s0 - m_new);
        float p1 = (m_new == -INFINITY) ? 0.f : exp2f(s1 - m_new);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        ps += __shfl_xor_sync(0xffffffffu, ps, 4);
        l = l * corr + ps;
        m = m_new;
        Ps[r * (BN + 1) + c4] = p0;
        Ps[r * (BN + 1) + c4 + 8] = p1;
        __syncwarp();

        #pragma unroll
        for (int t = 0; t < MAXD / 8; ++t) {
            int dd = c4 + 8 * t;
            if (dd < d) {
                float a = acc[t] * corr;
                #pragma unroll
                for (int jj = 0; jj < BN; ++jj) a += Ps[r * (BN + 1) + jj] * Vs[jj * d + dd];
                acc[t] = a;
            }
        }
    }

    if (nsplit > 1) {                       // partial result of split blockIdx.z (unnormalized)
        if (rr < rows) {
            size_t grow = (size_t)blockIdx.y * rows + rr;               // row index over all (batch, kv head) groups
            size_t slot = (size_t)blockIdx.z * ((size_t)gridDim.y * rows) + grow;
            if (c4 == 0) { part_m[slot] = m; part_l[slot] = l; }
            #pragma unroll
            for (int t = 0; t < MAXD / 8; ++t) {
                int dd = c4 + 8 * t;
                if (dd < d) part_o[slot * d + dd] = acc[t];
            }
        }
        return;
    }
    if (rr < rows) {
        float inv = 1.f / l;
        #pragma unroll
        for (int t = 0; t < MAXD / 8; ++t) {
            int dd = c4 + 8 * t;
            if (dd < d) O[(size_t)rr * d + dd] = acc[t] * inv;
        }
    }
}

// Merge the nsplit partials of every row: out = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s,  M = max_s m_s.
// Layout of Q/output rows: the group matrix of (b, kv head) is contiguous, so row `grow` of the partials is row `grow`
// of the output.
__global__ void merge_kernel(const float* part_o, const float* part_m, const float* part_l, float* O, int d,
                             size_t nrows, int nsplit) {
    size_t row = blockIdx.x;
    int dd = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, part_m[s * nrows + row]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        size_t slot = s * nrows + row;
        float w = exp2f(part_m[slot] - M);          // empty split: m = -inf, w = 0 (M is finite: split 0 sees key 0)
        L += w * part_l[slot];
        if (dd < d) a += w * part_o[slot * d + dd];
    }
    if (dd < d) O[row * d + dd] = a / L;
}

void solve(const float* Q, const float* K, const float* V, float* output,
           int B, int Hq, int Hkv, int Sq, int Skv, int d) {
    const float log2e = 1.4426950408889634f;
    float scale_log2 = log2e / sqrtf((float)d);
    int rows = (Hq / Hkv) * Sq;
    size_t smem = ((size_t)BM * (d + 1) + BN * (d + 1) + BN * d + BM * (BN + 1)) * sizeof(float);
    int blocks0 = ((rows + BM - 1) / BM) * B * Hkv;
    // split the keys only when the grid would leave the GPU idle, and never below 256 keys per split
    int nsplit = 1, per = (Skv + BN - 1) / BN * BN;
    if (false && blocks0 < 264) {   // alternative: split-K switched off
        nsplit = min((264 + blocks0 - 1) / blocks0, max(1, Skv / 256));
        per = ((Skv + nsplit - 1) / nsplit + BN - 1) / BN * BN;
        nsplit = (Skv + per - 1) / per;
    }
    static float* scratch = nullptr;
    static size_t cap = 0;
    size_t nrows = (size_t)B * Hkv * rows;                          // = B * Hq * Sq
    float *po = nullptr, *pm = nullptr, *pl = nullptr;
    if (nsplit > 1) {
        size_t need = (size_t)nsplit * nrows * (d + 2);
        if (need > cap) {
            if (scratch) cudaFree(scratch);
            cudaMalloc(&scratch, need * sizeof(float));
            cap = need;
        }
        po = scratch; pm = po + (size_t)nsplit * nrows * d; pl = pm + (size_t)nsplit * nrows;
    }
    gqa_kernel<<<dim3((rows + BM - 1) / BM, B * Hkv, nsplit), NT, smem>>>(Q, K, V, output, Hq, Hkv, Sq, Skv, d,
                                                                           scale_log2, per, nsplit, po, pm, pl);
    if (nsplit > 1) merge_kernel<<<(unsigned)nrows, 128>>>(po, pm, pl, output, d, nrows, nsplit);
}
