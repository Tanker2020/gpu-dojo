#include <cuda_runtime.h>

__global__ void row_argmax_kernel(const float* input, int* output, int M, int N) {
    // TODO: output[row] = index of the maximum of input[row, :]
}

// input (M x N, row-major) and output (M ints) are device pointers.
void solve(const float* input, int* output, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;   // one thread per row: a correct starting point
    row_argmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
