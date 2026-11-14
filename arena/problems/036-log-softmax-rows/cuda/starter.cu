#include <cuda_runtime.h>

__global__ void log_softmax_kernel(const float* input, float* output, int M, int N) {
    // TODO: output[row][j] = input[row][j] - log(sum_k exp(input[row][k])), computed stably
}

// input and output (M x N, row-major) are device pointers.
void solve(const float* input, float* output, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;   // one thread per row: a correct starting point
    log_softmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
