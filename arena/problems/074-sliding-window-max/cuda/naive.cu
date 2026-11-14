#include <cuda_runtime.h>

// Naive: one thread per output scans its window of W elements. O(N * W) work and loads; every input element is read by W
// different threads (the caches absorb most of it, but the instruction count is W per output).
__global__ void window_max(const float* x, float* out, int outN, int W) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outN) return;
    float m = x[i];
    for (int j = 1; j < W; ++j) m = fmaxf(m, x[i + j]);
    out[i] = m;
}

void solve(const float* x, float* out, int N, int W) {
    int outN = N - W + 1;
    window_max<<<(outN + 255) / 256, 256>>>(x, out, outN, W);
}
