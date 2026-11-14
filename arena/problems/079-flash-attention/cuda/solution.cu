#include <cuda_runtime.h>
#include <math.h>

// FlashAttention forward for head dimension 64, on CUDA cores with register tiling.
//
// A block owns BM = 64 query rows and walks over the keys in tiles of BN = 64.  256 threads are arranged as a
// 16 x 16 grid (ty = row group, tx = column group): thread (ty, tx) computes the 4 x 4 patch of scores
// S[4*ty .. 4*ty+3][4*tx .. 4*tx+3] of the tile and later owns the 4 x 4 patch of the output
// O[4*ty ..][4*tx ..] (columns of the head dimension).  Per tile it needs one 128-bit shared-memory load for 4
// queries, one for 4 keys and does 16 FMAs.  Nothing of size S x S is ever stored: per row we keep the running
// maximum m, the running sum l and the output accumulator, and rescale them when the maximum grows.
//
// Shared memory (48 KB): Qt[k][row] (transposed Q tile), Kt[k][key] (transposed K tile) which is reused as Pt[key][row]
// (probabilities) once the scores are in registers, and Vs[key][c].
#define D 64
#define BM 64
#define BN 64
#define NT 256

__global__ void __launch_bounds__(NT, 2)
flash_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
             float* __restrict__ O, float* __restrict__ lse, int S, int causal, float scale_log2) {
    extern __shared__ __align__(16) float smem[];
    float* Qt = smem;                 // [D][BM]
    float* Kt = Qt + D * BM;          // [D][BN], later Pt [BN][BM]
    float* Vs = Kt + D * BN;          // [BN][D]

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int q0 = (causal ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x) * BM;   // causal: longest blocks first

    // load the Q tile, transposed: thread -> (row = tid & 63, k-chunk = tid >> 6)
    {
        int r = tid & 63;
        for (int c = tid >> 6; c < D / 4; c += 4) {
            float4 v = (q0 + r < S) ? *reinterpret_cast<const float4*>(Q + (size_t)(q0 + r) * D + 4 * c)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
            Qt[(4 * c + 0) * BM + r] = v.x; Qt[(4 * c + 1) * BM + r] = v.y;
            Qt[(4 * c + 2) * BM + r] = v.z; Qt[(4 * c + 3) * BM + r] = v.w;
        }
    }

    float acc[4][4];
    float m[4], l[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY; l[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
    }

    const int jend = causal ? min(S, q0 + BM) : S;
    for (int j0 = 0; j0 < jend; j0 += BN) {
        __syncthreads();                                   // previous tile fully consumed (and Qt stored)
        {
            int r = tid & 63;                               // key row of this tile for the transposed K load
            for (int c = tid >> 6; c < D / 4; c += 4) {
                float4 v = (j0 + r < S) ? *reinterpret_cast<const float4*>(K + (size_t)(j0 + r) * D + 4 * c)
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
                Kt[(4 * c + 0) * BN + r] = v.x; Kt[(4 * c + 1) * BN + r] = v.y;
                Kt[(4 * c + 2) * BN + r] = v.z; Kt[(4 * c + 3) * BN + r] = v.w;
            }
            for (int idx = tid; idx < BN * D / 4; idx += NT) {
                int jj = idx / (D / 4), c = idx % (D / 4);
                float4 v = (j0 + jj < S) ? *reinterpret_cast<const float4*>(V + (size_t)(j0 + jj) * D + 4 * c)
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(Vs + jj * D + 4 * c) = v;
            }
        }
        __syncthreads();

        float sc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int c = 0; c < 4; ++c) sc[i][c] = 0.f;
        #pragma unroll 8
        for (int k = 0; k < D; ++k) {
            float4 a = *reinterpret_cast<const float4*>(Qt + k * BM + 4 * ty);
            float4 b = *reinterpret_cast<const float4*>(Kt + k * BN + 4 * tx);
            float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int c = 0; c < 4; ++c) sc[i][c] = fmaf(av[i], bv[c], sc[i][c]);
        }

        // scale, mask, online-softmax statistics (log2 domain)
        float corr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = q0 + 4 * ty + i;
            float mt = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int j = j0 + 4 * tx + c;
                bool vis = (j < S) && (!causal || j <= qi);
                sc[i][c] = vis ? sc[i][c] * scale_log2 : -INFINITY;
                mt = fmaxf(mt, sc[i][c]);
            }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 8));
            float mn = fmaxf(m[i], mt);
            bool dead = (mn == -INFINITY);                  // nothing visible yet: avoid inf - inf
            corr[i] = dead ? 1.f : exp2f(m[i] - mn);
            float ps = 0.f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sc[i][c] = dead ? 0.f : exp2f(sc[i][c] - mn);
                ps += sc[i][c];
            }
            l[i] = l[i] * corr[i] + ps;                     // per-thread partial sum; reduced across tx at the end
            m[i] = mn;
        }
        __syncthreads();                                    // everyone is done with Kt: reuse it for P^T
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float4*>(Kt + (4 * tx + c) * BM + 4 * ty) =
                make_float4(sc[0][c], sc[1][c], sc[2][c], sc[3][c]);
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][c] *= corr[i];
        #pragma unroll 8
        for (int j = 0; j < BN; ++j) {
            float4 p = *reinterpret_cast<const float4*>(Kt + j * BM + 4 * ty);
            float4 v = *reinterpret_cast<const float4*>(Vs + j * D + 4 * tx);
            float pv[4] = {p.x, p.y, p.z, p.w}, vv[4] = {v.x, v.y, v.z, v.w};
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
        int qi = q0 + 4 * ty + i;
        if (qi < S) {
            float inv = 1.f / ls;
            *reinterpret_cast<float4*>(O + (size_t)qi * D + 4 * tx) =
                make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
            if (tx == 0) lse[qi] = (m[i] + log2f(ls)) * 0.6931471805599453f;   // natural log of sum exp(s)
        }
    }
}

void solve(const float* Q, const float* K, const float* V, float* output, float* lse, int S, int causal) {
    static bool configured = false;
    const size_t smem = (size_t)(D * BM + D * BN + BN * D) * sizeof(float);   // 48 KB
    if (!configured) {
        cudaFuncSetAttribute(flash_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        configured = true;
    }
    const float log2e = 1.4426950408889634f;
    flash_kernel<<<(S + BM - 1) / BM, NT, smem>>>(Q, K, V, output, lse, S, causal, log2e / sqrtf((float)D));
}
