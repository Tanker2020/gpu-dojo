#include <cuda_runtime.h>
#include <stdint.h>

__global__ void invert_kernel(uint8_t* image, int numPixels) {
    // TODO: invert the R, G, B bytes of one pixel; keep alpha
}

// image: H x W pixels, 4 bytes each (R, G, B, A), row-major, inverted IN PLACE.
void solve(uint8_t* image, int H, int W) {
    int numPixels = H * W;
    int threads = 256;
    int blocks = (numPixels + threads - 1) / threads;
    invert_kernel<<<blocks, threads>>>(image, numPixels);
}
