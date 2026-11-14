#include <cuda_runtime.h>

// One thread per row. Neighbouring threads read addresses N floats apart: uncoalesced.
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        float s = 0.0f;
        for (int j = 0; j < N; ++j) s += A[(size_t)i * N + j] * x[j];
        y[i] = s;
    }
}

void solve(const float* A, const float* x, float* y, int M, int N) {
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
}
