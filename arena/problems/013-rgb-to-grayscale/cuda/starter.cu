#include <cuda_runtime.h>

__global__ void rgb_to_gray(const float* rgb, float* gray, int H, int W) {
    // TODO: one thread per pixel: gray = 0.299 R + 0.587 G + 0.114 B
}

// rgb: H x W pixels, interleaved (R, G, B, R, G, B, ...), row-major. gray: H x W.
void solve(const float* rgb, float* gray, int H, int W) {
    dim3 threads(32, 8);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    rgb_to_gray<<<blocks, threads>>>(rgb, gray, H, W);
}
