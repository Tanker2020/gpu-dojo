#include <cuda_runtime.h>
#include <math.h>

// The textbook formula: sum of c[k] * x^k with powf for every term.
__global__ void poly_kernel(const float* coeffs, const float* x, float* out, int D, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float xv = x[i], s = 0.0f;
        for (int k = 0; k < D; ++k) s += coeffs[k] * powf(xv, (float)k);
        out[i] = s;
    }
}

void solve(const float* coeffs, const float* x, float* out, int D, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    poly_kernel<<<blocks, threads>>>(coeffs, x, out, D, N);
}
