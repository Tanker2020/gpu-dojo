#include <cuda_runtime.h>

__global__ void matrix_copy(const float* input, float* output, int M, int N) {
    // TODO: compute this thread's (row, col) and copy one element
}

// input and output are M x N row-major device matrices.
void solve(const float* input, float* output, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    matrix_copy<<<blocks, threads>>>(input, output, M, N);
}
