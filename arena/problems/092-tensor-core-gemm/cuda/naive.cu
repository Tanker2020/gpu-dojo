#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// The "hello world" of tensor cores: one warp computes one 16 x 16 tile of C with WMMA, walking over K in steps of 16. The fragments are fed
// through a small per-warp staging buffer in shared memory (guarded copies with zero fill, so any M, N, K works). There is no reuse between warps:
// every warp re-reads its row panel of A and its column panel of B from global memory.
__global__ void wmma_warp_tile(const __half* A, const __half* B, float* C, int M, int N, int K) {
    __shared__ __align__(32) __half sa[4][16 * 16];
    __shared__ __align__(32) __half sb[4][16 * 16];
    __shared__ __align__(32) float sc[4][16 * 16];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = blockIdx.y * 16, col0 = (blockIdx.x * 4 + warp) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int e = lane; e < 256; e += 32) {
            int r = e >> 4, c = e & 15;
            sa[warp][e] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + k0 + c] : __float2half(0.0f);
            sb[warp][e] = (k0 + r < K && col0 + c < N) ? B[(size_t)(k0 + r) * N + col0 + c] : __float2half(0.0f);
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(a, sa[warp], 16);
        wmma::load_matrix_sync(b, sb[warp], 16);
        wmma::mma_sync(acc, a, b, acc);
        __syncwarp();
    }
    wmma::store_matrix_sync(sc[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int e = lane; e < 256; e += 32) {
        int r = e >> 4, c = e & 15;
        if (row0 + r < M && col0 + c < N) C[(size_t)(row0 + r) * N + col0 + c] = sc[warp][e];
    }
}

void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    dim3 grid((N + 63) / 64, (M + 15) / 16);
    wmma_warp_tile<<<grid, 128>>>(A, B, C, M, N, K);
}
