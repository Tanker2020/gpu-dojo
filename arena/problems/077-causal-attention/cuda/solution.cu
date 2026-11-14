#include <cuda_runtime.h>
#include <math.h>

// Fused causal attention with online softmax.  A block owns BM = 32 consecutive query rows, streams the keys
// 0 .. (last row of the block) through shared memory in tiles of BN = 16 and never looks at later keys.
// Only the tiles that straddle the diagonal need the per-element mask.  Blocks with the most keys (the
// bottom of the matrix) are scheduled first, so the short blocks fill the gaps at the end.
//
// Thread layout: 256 threads = 32 rows x 8 threads; thread (r, c4) scores key columns c4 and c4 + 8 of the
// tile and owns output columns c4, c4 + 8, ... of row r.
#define BM 32
#define BN 16
#define NT 256
#define MAXD 128

__global__ void causal_kernel(const float* Q, const float* K, const float* V, float* O, int S, int d,
                              float scale_log2) {
    extern __shared__ float smem[];
    const int ldq = d + 1;
    float* Qs = smem;                      // BM x ldq
    float* Ks = Qs + BM * ldq;             // BN x ldq
    float* Vs = Ks + BN * ldq;             // BN x d
    float* Ps = Vs + BN * d;               // BM x (BN + 1)

    const int tid = threadIdx.x, r = tid >> 3, c4 = tid & 7;
    const int q0 = (gridDim.x - 1 - blockIdx.x) * BM;   // longest blocks first
    const int qi = q0 + r;                               // this thread's query row

    for (int idx = tid; idx < BM * d; idx += NT) {
        int rr = idx / d, kk = idx % d;
        Qs[rr * ldq + kk] = (q0 + rr < S) ? Q[(size_t)(q0 + rr) * d + kk] : 0.f;
    }

    float acc[MAXD / 8];
    #pragma unroll
    for (int t = 0; t < MAXD / 8; ++t) acc[t] = 0.f;
    float m = -INFINITY, l = 0.f;

    const int jend = min(S, q0 + BM);      // keys at or after jend are in the future of every row of the block
    for (int j0 = 0; j0 < jend; j0 += BN) {
        __syncthreads();
        for (int idx = tid; idx < BN * d; idx += NT) {
            int jj = idx / d, kk = idx % d;
            bool ok = j0 + jj < S;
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
        // causal mask: key j is visible to query qi only if j <= qi (this also removes keys >= S for valid rows)
        s0 = (j0 + c4 <= qi) ? s0 * scale_log2 : -INFINITY;
        s1 = (j0 + c4 + 8 <= qi) ? s1 * scale_log2 : -INFINITY;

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

    if (qi < S) {
        float inv = 1.f / l;
        #pragma unroll
        for (int t = 0; t < MAXD / 8; ++t) {
            int dd = c4 + 8 * t;
            if (dd < d) O[(size_t)qi * d + dd] = acc[t] * inv;
        }
    }
}

void solve(const float* Q, const float* K, const float* V, float* output, int S, int d) {
    const float log2e = 1.4426950408889634f;
    float scale_log2 = log2e / sqrtf((float)d);
    size_t smem = ((size_t)BM * (d + 1) + BN * (d + 1) + BN * d + BM * (BN + 1)) * sizeof(float);
    causal_kernel<<<(S + BM - 1) / BM, NT, smem>>>(Q, K, V, output, S, d, scale_log2);
}
