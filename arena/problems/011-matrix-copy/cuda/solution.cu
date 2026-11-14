#include <cuda_runtime.h>

// x = column, y = row: a warp (32 consecutive threadIdx.x) reads and writes 128 contiguous bytes.
__global__ void matrix_copy(const float* input, float* output, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        size_t idx = (size_t)row * N + col;
        output[idx] = input[idx];
    }
}

void solve(const float* input, float* output, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    matrix_copy<<<blocks, threads>>>(input, output, M, N);
}
