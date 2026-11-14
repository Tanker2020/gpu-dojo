#include <cuda_runtime.h>
#include <math.h>

// Multi-head attention with a per-sequence key length. Grid = (query blocks, B*H): blockIdx.y selects the (batch, head)
// pair, whose Q/K/V/O slabs are S*d floats at offset bh*S*d; its batch's length lens[bh / H] is the number of valid keys.
// Same fused online-softmax loop as single-head attention: a block owns BM = 32 query rows, streams the valid keys in
// tiles of BN = 16 through shared memory and keeps (m, l, acc) per row in registers; the score matrix never exists.
//
// Thread layout: 256 threads = 32 rows x 8 threads. Thread (r, c4) computes the scores of columns c4 and
// c4 + 8 of the tile, and later owns output columns c4, c4 + 8, c4 + 16, ... of row r.
#define BM 32
#define BN 16
#define NT 256
#define MAXD 128

__global__ void attention_kernel(const float* Qg, const float* Kg, const float* Vg, const int* lens, float* Og,
                                 int H, int M, int d, float scale_log2) {
    const int bh = blockIdx.y;
    const int N = lens[bh / H];            // valid keys of this sequence (<= M = S)
    const size_t off = (size_t)bh * M * d;
    const float* Q = Qg + off; const float* K = Kg + off; const float* V = Vg + off; float* O = Og + off;
    extern __shared__ float smem[];
    const int ldq = d + 1;                 // padded row stride: avoids bank conflicts when columns are read
    float* Qs = smem;                      // BM x ldq
    float* Ks = Qs + BM * ldq;             // BN x ldq
    float* Vs = Ks + BN * ldq;             // BN x d
    float* Ps = Vs + BN * d;               // BM x (BN + 1)   probabilities of the current tile

    const int tid = threadIdx.x, r = tid >> 3, c4 = tid & 7;
    const int q0 = blockIdx.x * BM;

    for (int idx = tid; idx < BM * d; idx += NT) {
        int rr = idx / d, kk = idx % d;
        Qs[rr * ldq + kk] = (q0 + rr < M) ? Q[(size_t)(q0 + rr) * d + kk] : 0.f;
    }

    float acc[MAXD / 8];
    #pragma unroll
    for (int t = 0; t < MAXD / 8; ++t) acc[t] = 0.f;
    float m = -INFINITY, l = 0.f;          // running max (log2 domain) and running sum of exp2(s - m)

    for (int j0 = 0; j0 < N; j0 += BN) {
        __syncthreads();                   // everyone is done with the previous tile (and Qs is loaded)
        for (int idx = tid; idx < BN * d; idx += NT) {
            int jj = idx / d, kk = idx % d;
            bool ok = j0 + jj < N;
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
        s0 = (j0 + c4 < N) ? s0 * scale_log2 : -INFINITY;        // mask keys beyond N
        s1 = (j0 + c4 + 8 < N) ? s1 * scale_log2 : -INFINITY;

        float mt = fmaxf(s0, s1);          // max over the row's 16 columns: the 8 lanes of a row are adjacent
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
        float m_new = fmaxf(m, mt);
        float corr = exp2f(m - m_new);     // rescales everything accumulated under the old maximum
        float p0 = exp2f(s0 - m_new), p1 = exp2f(s1 - m_new);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        ps += __shfl_xor_sync(0xffffffffu, ps, 4);
        l = l * corr + ps;
        m = m_new;
        Ps[r * (BN + 1) + c4] = p0;
        Ps[r * (BN + 1) + c4 + 8] = p1;
        __syncwarp();                      // the 8 threads of a row live in one warp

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

    if (q0 + r < M) {
        float inv = 1.f / l;
        #pragma unroll
        for (int t = 0; t < MAXD / 8; ++t) {
            int dd = c4 + 8 * t;
            if (dd < d) O[(size_t)(q0 + r) * d + dd] = acc[t] * inv;
        }
    }
}

void solve(const float* Q, const float* K, const float* V, const int* lens, float* output,
           int B, int H, int S, int d) {
    int M = S;
    const float log2e = 1.4426950408889634f;
    float scale_log2 = log2e / sqrtf((float)d);
    size_t smem = ((size_t)BM * (d + 1) + BN * (d + 1) + BN * d + BM * (BN + 1)) * sizeof(float);
    attention_kernel<<<dim3((M + BM - 1) / BM, B * H), NT, smem>>>(Q, K, V, lens, output, H, M, d, scale_log2);
}
