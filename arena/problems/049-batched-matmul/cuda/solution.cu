#include <cuda_runtime.h>

// Batched SGEMM: ONE launch, gridDim.z = batch. The register-blocked kernel of the GEMM problem, templated on the
// block tile: 128 x 128 (8 x 8 outputs per thread) for large matrices, 64 x 64 (4 x 4 per thread) for small
// ones, where a 128-wide tile would waste three quarters of its threads on outputs that do not exist.
// 256 threads (16 x 16) per block; the k loop runs in steps of BK = 8 with a transposed, padded A tile in shared
// memory so the inner loop reads float4 only. Offsets of matrix b are computed in 64 bits.
#define BK 8
#define APAD 4

template <int BM, int BN>
__global__ void __launch_bounds__(256) bmm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                         int M, int N, int K) {
    constexpr int TM = BM / 16, TN = BN / 16;           // outputs per thread (8 or 4)
    __shared__ __align__(16) float As[BK][BM + APAD];
    __shared__ __align__(16) float Bs[BK][BN];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const float* a = A + (size_t)blockIdx.z * M * K;
    const float* b = B + (size_t)blockIdx.z * K * N;
    float* c = C + (size_t)blockIdx.z * M * N;

    float acc[TM][TN];
    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    int a_k = tid & 7, a_m = tid >> 3;                  // A tile: BM rows x 8 k, rows a_m + 32 r
    int b_n = tid % BN, b_k = tid / BN;                 // B tile: 8 k x BN cols, k = b_k + (256 / BN) r

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int r = 0; r < BM / 32; ++r) {
            int gm = row0 + a_m + 32 * r, gk = k0 + a_k;
            As[a_k][a_m + 32 * r] = (gm < M && gk < K) ? a[(size_t)gm * K + gk] : 0.0f;
        }
        for (int r = 0; r < BN / 32; ++r) {
            int kk = b_k + (256 / BN) * r, gk = k0 + kk, gn = col0 + b_n;
            Bs[kk][b_n] = (gk < K && gn < N) ? b[(size_t)gk * N + gn] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float av[TM], bv[TN];
#pragma unroll
            for (int q = 0; q < TM / 4; ++q) {
                float4 v = *reinterpret_cast<const float4*>(&As[k][q * 64 + ty * 4]);
                av[q * 4] = v.x; av[q * 4 + 1] = v.y; av[q * 4 + 2] = v.z; av[q * 4 + 3] = v.w;
            }
#pragma unroll
            for (int q = 0; q < TN / 4; ++q) {
                float4 v = *reinterpret_cast<const float4*>(&Bs[k][q * 64 + tx * 4]);
                bv[q * 4] = v.x; bv[q * 4 + 1] = v.y; bv[q * 4 + 2] = v.z; bv[q * 4 + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i) {
        int gm = row0 + (i / 4) * 64 + ty * 4 + (i % 4);
        if (gm >= M) continue;
        for (int j = 0; j < TN; ++j) {
            int gn = col0 + (j / 4) * 64 + tx * 4 + (j % 4);
            if (gn < N) c[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

void solve(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    if (M >= 128 && N >= 128) {
        dim3 grid((N + 127) / 128, (M + 127) / 128, batch);
        bmm<128, 128><<<grid, 256>>>(A, B, C, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64, batch);
        bmm<64, 64><<<grid, 256>>>(A, B, C, M, N, K);
    }
}
