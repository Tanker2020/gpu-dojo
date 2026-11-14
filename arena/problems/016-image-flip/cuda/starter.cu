#include <cuda_runtime.h>
#include <stdint.h>

__global__ void flip_kernel(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    // TODO: one thread per output pixel (row, col): copy the C bytes of input pixel (row, W - 1 - col)
}

// image and out: H x W pixels with C interleaved uint8 channels each, row-major.
void solve(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    dim3 threads(32, 8);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    flip_kernel<<<blocks, threads>>>(image, out, H, W, C);
}
