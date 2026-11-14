#include <cuda_runtime.h>
#include <stdint.h>

// One thread per output BYTE: decode (pixel, channel) with a divide and a modulo.
__global__ void flip_kernel(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)H * W * C;
    if (t < total) {
        size_t pixel = t / C;
        int k = (int)(t % C);
        int row = (int)(pixel / W);
        int col = (int)(pixel % W);
        out[t] = image[((size_t)row * W + (W - 1 - col)) * C + k];
    }
}

void solve(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    size_t total = (size_t)H * W * C;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    flip_kernel<<<blocks, threads>>>(image, out, H, W, C);
}
