#include <cuda_runtime.h>

// One thread per pixel. The three channels of a pixel are adjacent floats, and neighbouring
// threads handle neighbouring pixels, so a warp reads 96 contiguous bytes and writes 128.
__global__ void rgb_to_gray(const float* rgb, float* gray, int H, int W) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) {
        size_t p = (size_t)row * W + col;
        float r = rgb[3 * p], g = rgb[3 * p + 1], b = rgb[3 * p + 2];
        gray[p] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}

void solve(const float* rgb, float* gray, int H, int W) {
    dim3 threads(32, 8);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    rgb_to_gray<<<blocks, threads>>>(rgb, gray, H, W);
}
