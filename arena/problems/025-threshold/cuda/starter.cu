#include <cuda_runtime.h>
#include <stdint.h>

__global__ void threshold_kernel(const uint8_t* image, uint8_t* out, int T, int N) {
    // TODO: out[i] = image[i] > T ? 255 : 0
}

// image and out are device pointers with N bytes each.
void solve(const uint8_t* image, uint8_t* out, int T, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    threshold_kernel<<<blocks, threads>>>(image, out, T, N);
}
