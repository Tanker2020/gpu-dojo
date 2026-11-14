#include <cuda_runtime.h>

// Register-blocked SGEMM. A block of 256 threads (16 x 16) computes a 128 x 128 tile of C; each thread owns an
// 8 x 8 patch, made of four 4 x 4 quadrants so that shared-memory reads are float4 and conflict-free. The k loop
// runs in steps of BK = 8: the A tile (128 x 8) is stored TRANSPOSED in shared memory (As[k][m], padded) so that
// the 8 values a thread needs for one k are contiguous, the B tile (8 x 128) is stored as is. Each k step is
// 16 shared-memory reads for 64 FMAs. Out-of-range elements are loaded as 0; stores are guarded.
#define BM 128
#define BN 128
#define BK 8
#define APAD 4

__global__ void __launch_bounds__(256) sgemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                           int M, int N, int K, float alpha, float beta) {
    __shared__ __align__(16) float As[BK][BM + APAD];
    __shared__ __align__(16) float Bs[BK][BN];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    float acc[8][8];
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    // global -> shared mapping
    int a_k = tid & 7, a_m = tid >> 3;        // A tile: 128 rows x 8 k; thread covers rows a_m + 32 * r
    int b_n = tid & 127, b_k = tid >> 7;      // B tile: 8 k x 128 cols; thread covers k = b_k + 2 * r

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int r = 0; r < 4; ++r) {
            int gm = row0 + a_m + 32 * r, gk = k0 + a_k;
            As[a_k][a_m + 32 * r] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
        }
        for (int r = 0; r < 4; ++r) {
            int gk = k0 + b_k + 2 * r, gn = col0 + b_n;
            Bs[b_k + 2 * r][b_n] = (gk < K && gn < N) ? B[(size_t)gk * N + gn] : 0.0f;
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

    // epilogue: C = alpha * acc + beta * C   (C is not read when beta == 0)
    for (int i = 0; i < 8; ++i) {
        int gm = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (gm >= M) continue;
        for (int j = 0; j < 8; ++j) {
            int gn = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
            if (gn >= N) continue;
            float* c = &C[(size_t)gm * N + gn];
            *c = beta == 0.0f ? alpha * acc[i][j] : alpha * acc[i][j] + beta * *c;
        }
    }
}

void solve(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm<<<grid, 256>>>(A, B, C, M, N, K, alpha, beta);
}
