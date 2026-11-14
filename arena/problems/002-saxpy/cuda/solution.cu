#include <cuda_runtime.h>

// One thread per element: out[i] = a * x[i] + y[i]. The compiler fuses the multiply and the add
// into a single FMA instruction. Per element: 8 bytes loaded, 4 bytes stored, 2 FLOP, so the
// kernel is limited by DRAM bandwidth, not by arithmetic.
__global__ void saxpy_kernel(const float* x, const float* y, float* out, float a, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a * x[i] + y[i];
}

void solve(const float* x, const float* y, float* out, float a, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    saxpy_kernel<<<blocks, threads>>>(x, y, out, a, N);
}
