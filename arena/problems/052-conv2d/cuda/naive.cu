#include <cuda_runtime.h>

// Naive: one thread per output, the whole KH x KW window read from global memory (image and kernel). Correct, but
// every pixel is fetched from the L1/L2 up to KH * KW times, once per output that uses it, and the kernel
// weights are re-read too: 2 global loads per FMA.
__global__ void conv2d_naive(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= OH || j >= OW) return;
    float acc = 0.0f;
    for (int u = 0; u < KH; ++u)
        for (int v = 0; v < KW; ++v) acc += image[(size_t)(i + u) * W + j + v] * kern[u * KW + v];
    out[(size_t)i * OW + j] = acc;
}

void solve(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    dim3 block(32, 8), grid((OW + 31) / 32, (OH + 7) / 8);
    conv2d_naive<<<grid, block>>>(image, kern, out, H, W, KH, KW);
}
