#include <cuda_runtime.h>

// 2D launch: x = column, y = row. Consecutive threads in a warp (consecutive threadIdx.x) hit
// consecutive addresses, so loads and stores are coalesced. Both dimensions are guarded because
// neither M nor N is a multiple of the block size in general. size_t avoids 32-bit overflow in
// row * N + col for very large matrices.
__global__ void matrix_add(const float* A, const float* B, float* C, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        size_t idx = (size_t)row * N + col;
        C[idx] = A[idx] + B[idx];
    }
}

void solve(const float* A, const float* B, float* C, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    matrix_add<<<blocks, threads>>>(A, B, C, M, N);
}
