#include <cuda_runtime.h>

// Columns on x: a warp writes 32 consecutive floats of one output row.
__global__ void outer_kernel(const float* u, const float* v, float* out, int M, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < M && j < N) out[(size_t)i * N + j] = u[i] * v[j];
}

void solve(const float* u, const float* v, float* out, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    outer_kernel<<<blocks, threads>>>(u, v, out, M, N);
}
