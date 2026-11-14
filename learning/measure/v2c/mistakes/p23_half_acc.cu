// Mistake for p23: the accumulator is half, not float
using namespace nvcuda;
__global__ void wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K) {
    __shared__ __half tmp[4][256];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int row0 = (blockIdx.y * 2 + warp / 2) * 16, col0 = (blockIdx.x * 2 + warp % 2) * 16;
    if (row0 >= M || col0 >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc;
    wmma::fill_fragment(acc, __float2half(0.0f));
    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::load_matrix_sync(a, A + (size_t)row0 * K + k0, K);
        wmma::load_matrix_sync(b, B + (size_t)k0 * N + col0, N);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(tmp[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) C[(size_t)(row0 + i / 16) * N + col0 + i % 16] = __half2float(tmp[warp][i]);
}
