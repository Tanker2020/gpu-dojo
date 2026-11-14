#include <cuda_runtime.h>

// One thread per OUTPUT element: thread j picks a[j/2] or b[j/2] by parity.
__global__ void interleave_kernel(const float* a, const float* b, float* out, int total) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < total) out[j] = (j & 1) ? b[j >> 1] : a[j >> 1];
}

void solve(const float* a, const float* b, float* out, int N) {
    int total = 2 * N;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    interleave_kernel<<<blocks, threads>>>(a, b, out, total);
}
