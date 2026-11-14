// Puzzle 23 — Tensor Core GEMM (WMMA)
//
// C (M x N, float) = A (M x K, half) * B (K x N, half), all row-major. M, N and K are multiples of 16.
// Use the tensor cores through nvcuda::wmma: <mma.h> is already included for you, so you can write
// `using namespace nvcuda;` in your code. __half is the 16-bit float type from <cuda_fp16.h>.
//
// Launch: block = 128 threads = 4 warps in a 2 x 2 arrangement; each warp computes ONE 16 x 16 tile of C,
// so a block covers a 32 x 32 tile. Grid = (ceil(N / 32), ceil(M / 32)).
// When M or N is not a multiple of 32, some warps of the edge blocks have no tile: they must do nothing
// (and must not write outside C).

__global__ void wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // FILL ME IN (roughly 20 lines)
}
