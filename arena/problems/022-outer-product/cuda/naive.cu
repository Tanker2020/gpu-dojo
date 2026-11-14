#include <cuda_runtime.h>

// Rows on x: consecutive threads of a warp own consecutive ROWS, so their stores are N floats apart.
__global__ void outer_kernel(const float* u, const float* v, float* out, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < M && j < N) out[(size_t)i * N + j] = u[i] * v[j];
}

void solve(const float* u, const float* v, float* out, int M, int N) {
    dim3 threads(32, 8);
    dim3 blocks((M + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    outer_kernel<<<blocks, threads>>>(u, v, out, M, N);
}
