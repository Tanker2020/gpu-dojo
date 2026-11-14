#include <cuda_runtime.h>

// Horner's rule: D fused multiply-adds per point, no pow. The coefficients are staged once per block
// in shared memory (all threads read the same entry at the same time: a broadcast).
__global__ void poly_kernel(const float* coeffs, const float* x, float* out, int D, int N) {
    __shared__ float c[32];
    if (threadIdx.x < D) c[threadIdx.x] = coeffs[threadIdx.x];
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float xv = x[i];
        float r = c[D - 1];
        for (int k = D - 2; k >= 0; --k) r = fmaf(r, xv, c[k]);
        out[i] = r;
    }
}

void solve(const float* coeffs, const float* x, float* out, int D, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    poly_kernel<<<blocks, threads>>>(coeffs, x, out, D, N);
}
