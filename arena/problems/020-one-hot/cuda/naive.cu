#include <cuda_runtime.h>

// One thread per row: each thread writes its whole row serially. Neighbouring threads of a warp
// write addresses C floats apart, so every store instruction touches 32 different sectors.
__global__ void one_hot_kernel(const int* labels, float* out, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int lab = labels[i];
        for (int j = 0; j < C; ++j) out[(size_t)i * C + j] = (j == lab) ? 1.0f : 0.0f;
    }
}

void solve(const int* labels, float* out, int N, int C) {
    int threads = 256, blocks = (N + threads - 1) / threads;
    one_hot_kernel<<<blocks, threads>>>(labels, out, N, C);
}
