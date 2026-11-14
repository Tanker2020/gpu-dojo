#include <cuda_runtime.h>

#define MAXK 31
__constant__ float c_kern[MAXK * MAXK];

// Middle ground: no shared memory, but the weights go to constant memory (a broadcast per warp instead of a
// global load per FMA). The image window is still read from global/L1 by every output.
__global__ void conv2d_const(const float* __restrict__ image, float* __restrict__ out, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= OH || j >= OW) return;
    float acc = 0.0f;
    for (int u = 0; u < KH; ++u)
        for (int v = 0; v < KW; ++v) acc += image[(size_t)(i + u) * W + j + v] * c_kern[u * KW + v];
    out[(size_t)i * OW + j] = acc;
}

void solve(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    cudaMemcpyToSymbol(c_kern, kern, (size_t)KH * KW * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    int OH = H - KH + 1, OW = W - KW + 1;
    dim3 block(32, 8), grid((OW + 31) / 32, (OH + 7) / 8);
    conv2d_const<<<grid, block>>>(image, out, H, W, KH, KW);
}
