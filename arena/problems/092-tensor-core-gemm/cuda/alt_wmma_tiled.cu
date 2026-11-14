#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// Tensor-core GEMM with shared-memory tiles. Block tile 128 x 128, k step 32, 256 threads = 8 warps arranged
// 2 (rows) x 4 (cols); each warp owns a 64 x 32 patch = 4 x 2 float accumulator fragments, so every A fragment
// loaded from shared memory feeds 2 MMAs and every B fragment 4. Tiles go global -> shared in 16-byte chunks
// (8 halves) when the row length allows it, element by element with zero fill otherwise; shared tiles are padded
// by 8 halves per row against bank conflicts. The epilogue stages each float fragment in shared memory
// and writes with bounds checks, so M, N, K can be anything. WMMA hides the register layout of the fragments and loads them one 16 x 16 tile at a time.
#define BM 128
#define BN 128
#define BK 32
#define LDA (BK + 8)
#define LDB (BN + 8)

__global__ void __launch_bounds__(256) hgemm(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
                                           int M, int N, int K) {
    // 128*40*2 = 10 KB for A, 32*136*2 = 8.5 KB for B; the epilogue staging (8 warps x 16 x 16 floats = 8 KB) reuses them.
    __shared__ __align__(128) __half As[BM * LDA];
    __shared__ __align__(128) __half Bs[BK * LDB];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = warp >> 2, wn = warp & 3;                       // warp grid 2 x 4
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    bool vecA = (K & 7) == 0, vecB = (N & 7) == 0;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile: 128 rows x 4 chunks of 8 halves = 512 chunks, 2 per thread
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, m = c >> 2, kc = (c & 3) * 8;
            int gm = row0 + m, gk = k0 + kc;
            __half* dst = &As[m * LDA + kc];
            if (vecA && gm < M && gk + 8 <= K) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&A[(size_t)gm * K + gk]);
            } else {
                for (int e = 0; e < 8; ++e) dst[e] = (gm < M && gk + e < K) ? A[(size_t)gm * K + gk + e] : __float2half(0.0f);
            }
        }
        // B tile: 32 rows x 16 chunks = 512 chunks, 2 per thread
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, kk = c >> 4, nc = (c & 15) * 8;
            int gk = k0 + kk, gn = col0 + nc;
            __half* dst = &Bs[kk * LDB + nc];
            if (vecB && gk < K && gn + 8 <= N) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&B[(size_t)gk * N + gn]);
            } else {
                for (int e = 0; e < 8; ++e) dst[e] = (gk < K && gn + e < N) ? B[(size_t)gk * N + gn + e] : __float2half(0.0f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], &As[(wm * 64 + i * 16) * LDA + ks], LDA);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[ks * LDB + wn * 32 + j * 16], LDB);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    // epilogue: float fragment -> shared staging (16 x 16 floats per warp) -> guarded global store
    float* stage = reinterpret_cast<float*>(As) + warp * 256;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(stage, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int gr = row0 + wm * 64 + i * 16, gc = col0 + wn * 32 + j * 16;
            for (int e = lane; e < 256; e += 32) {
                int r = e >> 4, c = e & 15;
                if (gr + r < M && gc + c < N) C[(size_t)(gr + r) * N + gc + c] = stage[e];
            }
            __syncwarp();
        }
    }
}

void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    hgemm<<<grid, 256>>>(A, B, C, M, N, K);
}
