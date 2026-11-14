// Mistake for p23: matrix_b declared col_major, B is row-major
// Puzzle 23 — Tensor Core GEMM (reference solution)

using namespace nvcuda;

__global__ void wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // Which 16x16 tile of C does THIS WARP own? The block is 4 warps in a 2x2 grid.
    int warp = threadIdx.x / 32;
    int row0 = (blockIdx.y * 2 + warp / 2) * 16;      // first row of the tile in C
    int col0 = (blockIdx.x * 2 + warp % 2) * 16;      // first column of the tile in C

    // The grid is rounded up to whole 32x32 blocks, so a warp can own a tile that lies outside C.
    // WMMA operations are warp-wide: the whole warp takes the same branch, which is fine (no barrier here).
    if (row0 >= M || col0 >= N) return;

    // A fragment is a 16x16 tile spread across the registers of the 32 lanes of the warp; you never index into it.
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // March along K, 16 at a time: acc += A_tile * B_tile on the tensor core.
    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::load_matrix_sync(a, A + (size_t)row0 * K + k0, K);   // leading dimension (row stride) = K
        wmma::load_matrix_sync(b, B + (size_t)k0 * N + col0, N);   // leading dimension = N
        wmma::mma_sync(acc, a, b, acc);
    }

    wmma::store_matrix_sync(C + (size_t)row0 * N + col0, acc, N, wmma::mem_row_major);
}
