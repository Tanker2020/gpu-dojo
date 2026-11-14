#include <cuda_runtime.h>
#include <math.h>

__global__ void leaky_relu_kernel(const float* x, float* out, float alpha, int N) {
    // TODO: compute this thread's global index and write out[i]
}

// x and out are device pointers (already on the GPU). N is the number of elements.
void solve(const float* x, float* out, float alpha, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    leaky_relu_kernel<<<blocks, threads>>>(x, out, alpha, N);
}
