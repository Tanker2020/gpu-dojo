#include <cuda_runtime.h>

__global__ void reverse_kernel(float* data, int N) {
    // TODO: thread i swaps data[i] with data[N - 1 - i] (only for the first half)
}

// data is a device pointer (already on the GPU) holding N floats; reverse it in place.
void solve(float* data, int N) {
    if (N < 2) return;   // nothing to swap; a launch with zero blocks would be an error
    int threads = 256;
    int blocks = (N / 2 + threads - 1) / threads;
    reverse_kernel<<<blocks, threads>>>(data, N);
}
