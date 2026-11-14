#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// First tensor-core version: one warp per 16 x 16 tile of C (no block-level tiling). For each k step the warp
// copies its 16 x 16 piece of A and of B into shared memory (zero-filled outside the matrices, so any M, N, K
// works), then runs one MMA. Every warp re-reads its row panel of A and column panel of B from global memory
// and each fragment is used by exactly one MMA, so it is limited by memory latency and issue rate instead of the
// tensor cores.
__global__ void hgemm_warp_tile(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    __shared__ __align__(128) __half sa[16 * 16], sb[16 * 16];
    __shared__ __align__(128) float sc[16 * 16];
    int lane = threadIdx.x;                                   // one warp per block
    int row0 = blockIdx.y * 16, col0 = blockIdx.x * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int e = lane; e < 256; e += 32) {
            int r = e >> 4, c = e & 15;
            sa[e] = (row0 + r < M && k0 + c < K) ? A[(size_t)(row0 + r) * K + k0 + c] : __float2half(0.0f);
            sb[e] = (k0 + r < K && col0 + c < N) ? B[(size_t)(k0 + r) * N + col0 + c] : __float2half(0.0f);
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(a, sa, 16);
        wmma::load_matrix_sync(b, sb, 16);
        wmma::mma_sync(acc, a, b, acc);
        __syncwarp();
    }
    wmma::store_matrix_sync(sc, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int e = lane; e < 256; e += 32) {
        int r = e >> 4, c = e & 15;
        if (row0 + r < M && col0 + c < N) C[(size_t)(row0 + r) * N + col0 + c] = __float2half(sc[e]);
    }
}

void solve(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    hgemm_warp_tile<<<grid, 32>>>(A, B, C, M, N, K);
}
