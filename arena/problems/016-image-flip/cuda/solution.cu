#include <cuda_runtime.h>
#include <stdint.h>

// One thread per output pixel, copying its C channel bytes from the mirrored input pixel.
// Consecutive threads (consecutive columns) read consecutive pixels in DESCENDING order and
// write consecutive pixels in ascending order, both contiguous within a warp.
__global__ void flip_kernel(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) {
        const uint8_t* src = image + ((size_t)row * W + (W - 1 - col)) * C;
        uint8_t* dst = out + ((size_t)row * W + col) * C;
        for (int k = 0; k < C; ++k) dst[k] = src[k];
    }
}

void solve(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    dim3 threads(32, 8);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    flip_kernel<<<blocks, threads>>>(image, out, H, W, C);
}
