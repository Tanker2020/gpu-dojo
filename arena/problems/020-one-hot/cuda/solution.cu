#include <cuda_runtime.h>

// One thread per output element, columns on x: a warp writes 32 consecutive floats of one row.
__global__ void one_hot_kernel(const int* labels, float* out, int N, int C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < C) out[(size_t)i * C + j] = (j == labels[i]) ? 1.0f : 0.0f;
}

void solve(const int* labels, float* out, int N, int C) {
    dim3 threads(32, 8);
    dim3 blocks((C + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);
    one_hot_kernel<<<blocks, threads>>>(labels, out, N, C);
}
