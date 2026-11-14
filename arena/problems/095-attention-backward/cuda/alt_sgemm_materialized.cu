#include <cuda_runtime.h>
#include <math.h>

// Same materialized plan as naive.cu (P and dS as M x N matrices in global memory), but all five matrix products go through one
// register-blocked SGEMM: a 128 x 128 tile per block of 256 threads, 8 x 8 per thread, k step 8, with arbitrary strides so that
// P^T, K^T, ... are read in place.  Fast products, but every element of P and dS still makes several round trips through DRAM.
#define BM 128
#define BN 128
#define BK 8
#define APAD 4

// C[m][n] = alpha * sum_k A(m,k) B(k,n),  A(m,k) = A[m*sam + k*sak], B(k,n) = B[k*sbk + n*sbn], C row-major with leading dimension ldc.
__global__ void __launch_bounds__(256) sgemm(const float* __restrict__ A, long long sam, long long sak, const float* __restrict__ B, long long sbk,
                                           long long sbn, float* __restrict__ C, int ldc, int M, int N, int K, float alpha) {
    __shared__ __align__(16) float As[BK][BM + APAD];
    __shared__ __align__(16) float Bs[BK][BN];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[8][8];
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const bool a_k_fast = (sak == 1), b_n_fast = (sbn == 1);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int r = 0; r < 4; ++r) {
            // when A is k-contiguous map threads along k, otherwise along m, so that global reads coalesce either way
            int m, k;
            if (a_k_fast) { k = tid & 7; m = (tid >> 3) + 32 * r; } else { m = (tid & 127) % 128; k = (tid >> 7) + 2 * r; }
            int gm = row0 + m, gk = k0 + k;
            As[k][m] = (gm < M && gk < K) ? A[gm * sam + gk * sak] : 0.0f;
        }
        for (int r = 0; r < 4; ++r) {
            int n, k;
            if (b_n_fast) { n = tid & 127; k = (tid >> 7) + 2 * r; } else { k = tid & 7; n = (tid >> 3) + 32 * r; }
            int gk = k0 + k, gn = col0 + n;
            Bs[k][n] = (gk < K && gn < N) ? B[gk * sbk + gn * sbn] : 0.0f;
        }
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
    for (int i = 0; i < 8; ++i) {
        int gm = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (gm >= M) continue;
        for (int j = 0; j < 8; ++j) {
            int gn = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
            if (gn < N) C[(size_t)gm * ldc + gn] = alpha * acc[i][j];
        }
    }
}

__global__ void softmax_rows(float* P, int N) {          // one block per row
    __shared__ float red[32];
    float* row = P + (size_t)blockIdx.x * N;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, row[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < blockDim.x / 32; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float z = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { float e = expf(row[j] - mx); row[j] = e; z += e; }
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = z;
    __syncthreads();
    z = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) z += red[w];
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] /= z;
}
__global__ void ds_rows(const float* P, float* dS, int N) {   // dS = P * (dP - sum_j P dP), dP is in dS on entry
    __shared__ float red[32];
    const float* p = P + (size_t)blockIdx.x * N;
    float* g = dS + (size_t)blockIdx.x * N;
    float a = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) a += p[j] * g[j];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) a += red[w];
    for (int j = threadIdx.x; j < N; j += blockDim.x) g[j] = p[j] * (g[j] - a);
}

static void gemm(const float* A, long long sam, long long sak, const float* B, long long sbk, long long sbn, float* C, int ldc, int M, int N, int K, float alpha) {
    sgemm<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), 256>>>(A, sam, sak, B, sbk, sbn, C, ldc, M, N, K, alpha);
}

void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ, float* dK, float* dV, int M, int N, int d, int dv) {
    float *P, *dS;
    cudaMalloc(&P, (size_t)M * N * sizeof(float));
    cudaMalloc(&dS, (size_t)M * N * sizeof(float));
    const float scale = 1.0f / sqrtf((float)d);
    gemm(Q, d, 1, K, 1, d, P, N, M, N, d, scale);                 // S = scale * Q K^T
    softmax_rows<<<M, 256>>>(P, N);
    gemm(P, 1, N, dO, dv, 1, dV, dv, N, dv, M, 1.0f);              // dV = P^T dO
    gemm(dO, dv, 1, V, 1, dv, dS, N, M, N, dv, 1.0f);              // dP = dO V^T
    ds_rows<<<M, 256>>>(P, dS, N);
    gemm(dS, N, 1, K, d, 1, dQ, d, M, d, N, scale);                // dQ = scale * dS K
    gemm(dS, 1, N, Q, d, 1, dK, d, N, d, M, scale);                // dK = scale * dS^T Q
    cudaFree(P);
    cudaFree(dS);
}
