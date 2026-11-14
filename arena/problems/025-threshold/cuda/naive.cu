#include <cuda_runtime.h>
#include <stdint.h>

// One thread per byte.
__global__ void threshold_kernel(const uint8_t* image, uint8_t* out, int T, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = image[i] > T ? 255 : 0;
}

void solve(const uint8_t* image, uint8_t* out, int T, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    threshold_kernel<<<blocks, threads>>>(image, out, T, N);
}
