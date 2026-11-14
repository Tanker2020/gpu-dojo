#include <cuda_runtime.h>

__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    // TODO: y[row] = dot(A[row, :], x)
}

// A (M x N, row-major), x (N) and y (M) are device pointers.
void solve(const float* A, const float* x, float* y, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;   // one thread per row: a correct starting point
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
}
