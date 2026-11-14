#include <cuda_runtime.h>

// Rows on x: a warp (32 consecutive threadIdx.x) touches 32 different ROWS, i.e. addresses
// N floats apart. Correct, but every load and store is uncoalesced.
__global__ void matrix_copy(const float* input, float* output, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        size_t idx = (size_t)row * N + col;
        output[idx] = input[idx];
    }
}

void solve(const float* input, float* output, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((M + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    matrix_copy<<<blocks, threads>>>(input, output, M, N);
}
