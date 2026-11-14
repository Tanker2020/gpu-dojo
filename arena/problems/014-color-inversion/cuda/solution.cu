#include <cuda_runtime.h>
#include <stdint.h>

// One thread per PIXEL: a single 4-byte load and a single 4-byte store. cudaMalloc memory is
// 256-byte aligned, so the uchar4 reinterpretation is legal. Alpha (w) is untouched.
__global__ void invert_kernel(uchar4* image, int numPixels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numPixels) {
        uchar4 p = image[i];
        p.x = 255 - p.x;
        p.y = 255 - p.y;
        p.z = 255 - p.z;
        image[i] = p;
    }
}

void solve(uint8_t* image, int H, int W) {
    int numPixels = H * W;
    int threads = 256;
    int blocks = (numPixels + threads - 1) / threads;
    invert_kernel<<<blocks, threads>>>(reinterpret_cast<uchar4*>(image), numPixels);
}
