#include <cuda_runtime.h>

__global__ void poly_kernel(const float* coeffs, const float* x, float* out, int D, int N) {
    // TODO: evaluate the polynomial at x[i] (Horner's rule)
}

// coeffs (D floats, ascending powers), x and out (N floats) are device pointers.
void solve(const float* coeffs, const float* x, float* out, int D, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    poly_kernel<<<blocks, threads>>>(coeffs, x, out, D, N);
}
