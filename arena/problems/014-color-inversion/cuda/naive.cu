#include <cuda_runtime.h>
#include <stdint.h>

// One thread per BYTE: 1-byte loads and stores, four times as many threads and memory
// instructions as necessary.
__global__ void invert_kernel(uint8_t* image, int numBytes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numBytes && (i & 3) != 3) image[i] = 255 - image[i];
}

void solve(uint8_t* image, int H, int W) {
    int numBytes = 4 * H * W;
    int threads = 256;
    int blocks = (numBytes + threads - 1) / threads;
    invert_kernel<<<blocks, threads>>>(image, numBytes);
}
