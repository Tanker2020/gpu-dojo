#include <cuda_runtime.h>

// Doubling in GLOBAL memory: log2(W) kernel launches, each one a full pass a[i] = max(a[i], a[i + m]) between two scratch
// buffers (the same algorithm as the shared-memory solution, without the tiling): about 8 bytes of DRAM traffic per element
// per step, instead of one read and one write in total.
__global__ void step(const float* src, float* dst, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i + m < n ? fmaxf(src[i], src[i + m]) : src[i];
}
__global__ void finish(const float* a, float* out, int outN, int W, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < outN) out[i] = fmaxf(a[i], a[i + W - m]);
}
__global__ void copy(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

void solve(const float* x, float* out, int N, int W) {
    static float *b0 = nullptr, *b1 = nullptr;          // scratch kept between calls
    static size_t cap = 0;
    if ((size_t)N > cap) {
        if (b0) { cudaFree(b0); cudaFree(b1); }
        cudaMalloc(&b0, (size_t)N * sizeof(float));
        cudaMalloc(&b1, (size_t)N * sizeof(float));
        cap = N;
    }
    int blocks = (N + 255) / 256;
    const float* src = x;
    float* dst = b0;
    int m = 1;
    while (2 * m <= W) {
        step<<<blocks, 256>>>(src, dst, N, m);
        src = dst;
        dst = (dst == b0) ? b1 : b0;
        m *= 2;
    }
    int outN = N - W + 1;
    finish<<<(outN + 255) / 256, 256>>>(src, out, outN, W, m);
}
