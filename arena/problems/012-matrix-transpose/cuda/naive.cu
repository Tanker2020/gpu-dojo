#include <cuda_runtime.h>

// Direct transpose: one thread per element. Reads are coalesced (consecutive x = consecutive
// columns), but consecutive threads write addresses `rows` floats apart: every store of a
// warp hits 32 different memory segments.
__global__ void transpose_kernel(const float* input, float* output, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) output[(size_t)c * rows + r] = input[(size_t)r * cols + c];
}

void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads(32, 8);
    dim3 blocks((cols + 31) / 32, (rows + 7) / 8);
    transpose_kernel<<<blocks, threads>>>(input, output, rows, cols);
}
