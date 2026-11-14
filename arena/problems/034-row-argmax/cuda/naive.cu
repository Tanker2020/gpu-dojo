#include <cuda_runtime.h>

// One thread per row. At every step the 32 threads of a warp read addresses N floats apart (a different
// cache line each), and only M threads exist in total.
__global__ void row_argmax_kernel(const float* input, int* output, int M, int N) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    const float* p = input + (size_t)r * N;
    int best = 0;
    float bv = p[0];
    for (int j = 1; j < N; ++j)
        if (p[j] > bv) { bv = p[j]; best = j; }
    output[r] = best;
}

void solve(const float* input, int* output, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    row_argmax_kernel<<<blocks, threads>>>(input, output, M, N);
}
