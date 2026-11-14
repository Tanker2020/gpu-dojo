#include <cuda_runtime.h>

__global__ void matrix_add(const float* A, const float* B, float* C, int M, int N) {
    // TODO: compute this thread's (row, col) and add one pair of elements
}

// A, B, C are M x N row-major device matrices: element (row, col) is at [row * N + col].
void solve(const float* A, const float* B, float* C, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    matrix_add<<<blocks, threads>>>(A, B, C, M, N);
}
