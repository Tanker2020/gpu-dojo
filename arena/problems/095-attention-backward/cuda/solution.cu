#include <cuda_runtime.h>
#include <math.h>

// Attention backward without ever storing the M x N matrices (the FlashAttention-2 idea, on CUDA cores, d and dv <= 64).
//
// Notation: s = scale * q.k, P = softmax(s) per row, dP = dO.v, D_i = sum_j P_ij dP_ij (= dO_i . O_i), dS = P * (dP - D_i).
//   dV = P^T dO     dQ = scale * dS K     dK = scale * dS^T Q
// O is not an input, so D_i has to come from a pass over the keys: P_ij * dP_ij summed with the online-softmax rescaling.
//
// Kernel 1 (one block per 64 queries): pass A walks over all key tiles keeping the running (max, sum, sum of p*dP) per row, which
//   gives the log-sum-exp L_i and D_i; pass B walks over the key tiles again, rebuilds P and dS in registers and accumulates dQ.
// Kernel 2 (one block per 64 keys): walks over all query tiles, rebuilds P and dS from L_i and D_i and accumulates dV and dK.
// A tile is 64 x 64, 256 threads as 16 x 16: thread (ty, tx) holds the 4 x 4 patch of rows 4ty.., columns 4tx..; tiles are stored
// transposed in shared memory (Xt[feature][row]) so that the k loop reads one float4 per operand.  Products whose sum runs over rows
// (dV, dK, dQ) use the "minor axis" form: both operands are read along their contiguous axis, with rows padded to 68 floats.
#define TB 64
#define NT 256
#define LDP 68

__device__ __forceinline__ void load_t(float* dst, const float* __restrict__ src, int r0, int rows, int dd, int tid) {
    const int r = tid & 63;
    for (int c = tid >> 6; c < dd; c += 4) dst[c * TB + r] = (r0 + r < rows) ? src[(size_t)(r0 + r) * dd + c] : 0.f;
}

__device__ __forceinline__ void patch_dot(float acc[4][4], const float* A, const float* B, int kdim, int ty, int tx) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
#pragma unroll 4
    for (int k = 0; k < kdim; ++k) {
        const float4 a = *reinterpret_cast<const float4*>(A + k * TB + 4 * ty);
        const float4 b = *reinterpret_cast<const float4*>(B + k * TB + 4 * tx);
        const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][c] = fmaf(av[i], bv[c], acc[i][c]);
    }
}

// acc[ci][jj] += sum_{kk<64} X[(4ty+ci)*TB + kk] * Y[(tx+16jj)*LDP + kk]    (X: 64 wide rows, Y: padded rows)
__device__ __forceinline__ void patch_rows(float acc[4][4], const float* X, const float* Y, int ty, int tx) {
#pragma unroll 4
    for (int kk = 0; kk < TB; kk += 4) {
        float4 xv[4], yv[4];
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) xv[ci] = *reinterpret_cast<const float4*>(X + (4 * ty + ci) * TB + kk);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) yv[jj] = *reinterpret_cast<const float4*>(Y + (tx + 16 * jj) * LDP + kk);
#pragma unroll
        for (int ci = 0; ci < 4; ++ci)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
                acc[ci][jj] += xv[ci].x * yv[jj].x + xv[ci].y * yv[jj].y + xv[ci].z * yv[jj].z + xv[ci].w * yv[jj].w;
    }
}

__global__ void __launch_bounds__(NT) bwd_q_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                                   const float* __restrict__ dO, float* __restrict__ dQ, float* __restrict__ Lg,
                                                   float* __restrict__ Dg, int M, int N, int d, int dv, float scale, float sl2) {
    extern __shared__ __align__(16) float smem[];
    float* Qt = smem;                    // [64][64]
    float* dOt = Qt + TB * TB;
    float* Kt = dOt + TB * TB;
    float* Vt = Kt + TB * TB;
    float* DS = Vt + TB * TB;            // [64][LDP]  dS[q][key]
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int q0 = blockIdx.x * TB;
    load_t(Qt, Q, q0, M, d, tid);
    load_t(dOt, dO, q0, M, dv, tid);

    float m[4], l[4], da[4], L2[4], Di[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { m[i] = -INFINITY; l[i] = 0.f; da[i] = 0.f; }

    for (int j0 = 0; j0 < N; j0 += TB) {                       // pass A: statistics
        __syncthreads();
        load_t(Kt, K, j0, N, d, tid);
        load_t(Vt, V, j0, N, dv, tid);
        __syncthreads();
        float sc[4][4], dp[4][4];
        patch_dot(sc, Qt, Kt, d, ty, tx);
        patch_dot(dp, dOt, Vt, dv, ty, tx);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mt = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sc[i][c] = (j0 + 4 * tx + c < N) ? sc[i][c] * sl2 : -INFINITY;
                mt = fmaxf(mt, sc[i][c]);
            }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 8));
            const float mn = fmaxf(m[i], mt), corr = exp2f(m[i] - mn);
            float ps = 0.f, pd = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) { const float p = exp2f(sc[i][c] - mn); ps += p; pd += p * dp[i][c]; }
            l[i] = l[i] * corr + ps;
            da[i] = da[i] * corr + pd;
            m[i] = mn;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ls = l[i], ds = da[i];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) { ls += __shfl_xor_sync(0xffffffffu, ls, o); ds += __shfl_xor_sync(0xffffffffu, ds, o); }
        L2[i] = m[i] + log2f(ls);
        Di[i] = ds / ls;
        if (tx == 0 && q0 + 4 * ty + i < M) { Lg[q0 + 4 * ty + i] = L2[i]; Dg[q0 + 4 * ty + i] = Di[i]; }
    }

    float acc[4][4];                                           // dQ^T patch: rows c = 4ty + ci, columns q = tx + 16 jj
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][c] = 0.f;
    for (int j0 = 0; j0 < N; j0 += TB) {                       // pass B: dQ
        __syncthreads();
        load_t(Kt, K, j0, N, d, tid);
        load_t(Vt, V, j0, N, dv, tid);
        __syncthreads();
        float sc[4][4], dp[4][4];
        patch_dot(sc, Qt, Kt, d, ty, tx);
        patch_dot(dp, dOt, Vt, dv, ty, tx);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float p = (j0 + 4 * tx + c < N) ? exp2f(sc[i][c] * sl2 - L2[i]) : 0.f;
                v[c] = p * (dp[i][c] - Di[i]);
            }
            *reinterpret_cast<float4*>(DS + (4 * ty + i) * LDP + 4 * tx) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
        patch_rows(acc, Kt, DS, ty, tx);
    }
#pragma unroll
    for (int ci = 0; ci < 4; ++ci)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int q = q0 + tx + 16 * jj, c = 4 * ty + ci;
            if (q < M && c < d) dQ[(size_t)q * d + c] = scale * acc[ci][jj];
        }
}

__global__ void __launch_bounds__(NT) bwd_kv_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                                    const float* __restrict__ dO, const float* __restrict__ Lg, const float* __restrict__ Dg,
                                                    float* __restrict__ dK, float* __restrict__ dV, int M, int N, int d, int dv,
                                                    float scale, float sl2) {
    extern __shared__ __align__(16) float smem[];
    float* Kt = smem;
    float* Vt = Kt + TB * TB;
    float* Qt = Vt + TB * TB;
    float* dOt = Qt + TB * TB;
    float* Pt = dOt + TB * TB;           // [64 keys][LDP]  P (then dS) transposed: [key][q]
    float* Ls = Pt + TB * LDP;
    float* Ds = Ls + TB;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int j0 = blockIdx.x * TB;
    load_t(Kt, K, j0, N, d, tid);
    load_t(Vt, V, j0, N, dv, tid);
    float aV[4][4], aK[4][4];            // rows c = 4ty + ci, columns key = tx + 16 jj
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) { aV[i][c] = 0.f; aK[i][c] = 0.f; }

    for (int q0 = 0; q0 < M; q0 += TB) {
        __syncthreads();
        load_t(Qt, Q, q0, M, d, tid);
        load_t(dOt, dO, q0, M, dv, tid);
        if (tid < TB) { Ls[tid] = (q0 + tid < M) ? Lg[q0 + tid] : 0.f; Ds[tid] = (q0 + tid < M) ? Dg[q0 + tid] : 0.f; }
        __syncthreads();
        float sc[4][4], dp[4][4];
        patch_dot(sc, Qt, Kt, d, ty, tx);
        patch_dot(dp, dOt, Vt, dv, ty, tx);
        float p[4][4], ds[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const bool ok = (q0 + 4 * ty + i < M) && (j0 + 4 * tx + c < N);
                p[i][c] = ok ? exp2f(sc[i][c] * sl2 - Ls[4 * ty + i]) : 0.f;
                ds[i][c] = p[i][c] * (dp[i][c] - Ds[4 * ty + i]);
            }
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float4*>(Pt + (4 * tx + c) * LDP + 4 * ty) = make_float4(p[0][c], p[1][c], p[2][c], p[3][c]);
        __syncthreads();
        patch_rows(aV, dOt, Pt, ty, tx);                       // dV^T[c][key] += sum_q dO^T[c][q] P^T[key][q]
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<float4*>(Pt + (4 * tx + c) * LDP + 4 * ty) = make_float4(ds[0][c], ds[1][c], ds[2][c], ds[3][c]);
        __syncthreads();
        patch_rows(aK, Qt, Pt, ty, tx);                        // dK^T[c][key] += sum_q Q^T[c][q] dS^T[key][q]
    }
#pragma unroll
    for (int ci = 0; ci < 4; ++ci)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int key = j0 + tx + 16 * jj, c = 4 * ty + ci;
            if (key < N) {
                if (c < dv) dV[(size_t)key * dv + c] = aV[ci][jj];
                if (c < d) dK[(size_t)key * d + c] = scale * aK[ci][jj];
            }
        }
}

void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ, float* dK, float* dV, int M, int N, int d, int dv) {
    const size_t smem1 = (size_t)(4 * TB * TB + TB * LDP) * sizeof(float);
    const size_t smem2 = (size_t)(4 * TB * TB + TB * LDP + 2 * TB) * sizeof(float);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(bwd_q_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
        cudaFuncSetAttribute(bwd_kv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
        configured = true;
    }
    float *Lg = nullptr, *Dg = nullptr;
    cudaMalloc(&Lg, (size_t)M * sizeof(float));
    cudaMalloc(&Dg, (size_t)M * sizeof(float));
    const float scale = 1.0f / sqrtf((float)d), sl2 = scale * 1.4426950408889634f;
    bwd_q_kernel<<<(M + TB - 1) / TB, NT, smem1>>>(Q, K, V, dO, dQ, Lg, Dg, M, N, d, dv, scale, sl2);
    bwd_kv_kernel<<<(N + TB - 1) / TB, NT, smem2>>>(Q, K, V, dO, Lg, Dg, dK, dV, M, N, d, dv, scale, sl2);
    cudaFree(Lg);
    cudaFree(Dg);
}
