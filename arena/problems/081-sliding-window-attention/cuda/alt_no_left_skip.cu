#include <cuda_runtime.h>
#include <math.h>

// ALTERNATIVE (no tile skipping on the left): fused sliding-window attention that starts every block at key 0 and masks.
// Fused sliding-window attention with online softmax.  A block owns BM = 32 consecutive query rows of one head
// (blockIdx.y) and only visits the key tiles that overlap the union of its rows' windows:
// keys  max(0, q0 - W + 1)  ..  min(S, q0 + BM) - 1  (rounded down to a tile).  The work per row is therefore O(W),
// not O(S).  Individual rows still mask their own window: j <= i and j >= i - W + 1.
// Because the window start moves with the row, the first visited tile can be entirely outside the window of some rows
// of the block; those rows have a running maximum of -inf after that tile, which the update must tolerate.
#define BM 32
#define BN 16
#define NT 256
#define MAXD 128

__global__ void window_kernel(const float* Qg, const float* Kg, const float* Vg, float* Og, int S, int d, int W,
                              float scale_log2) {
    const size_t off = (size_t)blockIdx.y * S * d;
    const float* Q = Qg + off; const float* K = Kg + off; const float* V = Vg + off; float* O = Og + off;
    extern __shared__ float smem[];
    const int ldq = d + 1;
    float* Qs = smem;                      // BM x ldq
    float* Ks = Qs + BM * ldq;             // BN x ldq
    float* Vs = Ks + BN * ldq;             // BN x d
    float* Ps = Vs + BN * d;               // BM x (BN + 1)

    const int tid = threadIdx.x, r = tid >> 3, c4 = tid & 7;
    const int q0 = blockIdx.x * BM;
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
    const long long lo = (long long)q0 - W + 1;                   // first key any row of the block can see
    const int jbeg = 0;   // ALTERNATIVE: do not skip the tiles left of the window
    for (int j0 = jbeg; j0 < jend; j0 += BN) {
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
                {   // window of this row: qi - W + 1 <= j <= qi
            long long first = (long long)qi - W + 1;
            int j = j0 + c4;
            s0 = (j <= qi && j >= first) ? s0 * scale_log2 : -INFINITY;
            j += 8;
            s1 = (j <= qi && j >= first) ? s1 * scale_log2 : -INFINITY;
        }

        float mt = fmaxf(s0, s1);
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
        float m_new = fmaxf(m, mt);
        // a row can have seen no visible key yet (first tile left of its window, or a padding row): avoid inf - inf = NaN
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

void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d, int W) {
    const float log2e = 1.4426950408889634f;
    float scale_log2 = log2e / sqrtf((float)d);
    size_t smem = ((size_t)BM * (d + 1) + BN * (d + 1) + BN * d + BM * (BN + 1)) * sizeof(float);
    window_kernel<<<dim3((S + BM - 1) / BM, H), NT, smem>>>(Q, K, V, output, S, d, W, scale_log2);
}
