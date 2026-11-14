#include <cuda_runtime.h>

__global__ void transpose_kernel(const float* input, float* output, int rows, int cols) {
    // TODO
}

// input is rows x cols, output is cols x rows; both row-major device pointers.
void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads(32, 8);
    dim3 blocks((cols + 31) / 32, (rows + 31) / 32);
    transpose_kernel<<<blocks, threads>>>(input, output, rows, cols);
}
