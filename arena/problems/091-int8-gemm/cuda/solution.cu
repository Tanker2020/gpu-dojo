#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
using namespace nvcuda;

// int8 tensor-core GEMM (WMMA, 16 x 16 x 16 signed-char fragments, int32 accumulators). Block tile 128 x 128, k step 64, 256 threads = 8 warps arranged
// 2 (rows) x 4 (cols); each warp owns a 64 x 32 patch = 4 x 2 accumulator fragments.
// WMMA wants every fragment pointer 32-byte aligned. A 16-element int8 row is only 16 bytes, so the tiles are stored in CHUNKED form:
//   As[kc][m][16]   the 16 k-values kc*16 .. kc*16+15 of row m, contiguous (a 16 x 16 fragment is then 256 contiguous bytes, ldm = 16);
//   Bs[nc][k][16]   the 16 n-values nc*16 .. nc*16+15 of row k.
// Global -> shared copies are 16-byte vector loads when the row length is a multiple of 16, byte by byte with zero fill otherwise (zeros add nothing
// to a dot product). The epilogue stages each int fragment in shared memory and stores with bounds checks, so M, N, K can be anything.
#define BM 128
#define BN 128
#define BK 64

__global__ void __launch_bounds__(256) igemm(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(128) int8_t As[(BK / 16) * BM * 16];     // 8 KB
    __shared__ __align__(128) int8_t Bs[(BN / 16) * BK * 16];     // 8 KB
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int wm = warp >> 2, wn = warp & 3;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    bool vecA = (K & 15) == 0, vecB = (N & 15) == 0;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[4][2];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile: 128 rows x 4 chunks of 16 = 512 chunks, 2 per thread
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, m = c >> 2, kc = c & 3;
            int gm = row0 + m, gk = k0 + kc * 16;
            int8_t* dst = &As[(kc * BM + m) * 16];
            if (vecA && gm < M && gk < K) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&A[(size_t)gm * K + gk]);
            } else {
                for (int e = 0; e < 16; ++e) dst[e] = (gm < M && gk + e < K) ? A[(size_t)gm * K + gk + e] : (int8_t)0;
            }
        }
        // B tile: 64 rows x 8 chunks of 16 = 512 chunks, 2 per thread
        for (int r = 0; r < 2; ++r) {
            int c = tid + r * 256, kk = c >> 3, nc = c & 7;
            int gk = k0 + kk, gn = col0 + nc * 16;
            int8_t* dst = &Bs[(nc * BK + kk) * 16];
            if (vecB && gk < K && gn < N) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&B[(size_t)gk * N + gn]);
            } else {
                for (int e = 0; e < 16; ++e) dst[e] = (gk < K && gn + e < N) ? B[(size_t)gk * N + gn + e] : (int8_t)0;
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> b[2];
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], &As[(ks * BM + wm * 64 + i * 16) * 16], 16);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[((wn * 2 + j) * BK + ks * 16) * 16], 16);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    // epilogue: fragment -> shared staging (16 x 16 ints per warp) -> guarded global store
    int* stage = reinterpret_cast<int*>(As) + warp * 256;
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

void solve(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    igemm<<<grid, 256>>>(A, B, C, M, N, K);
}
