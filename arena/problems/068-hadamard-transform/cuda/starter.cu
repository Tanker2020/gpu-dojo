#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x, y: M rows of n floats each (n is a power of two). For every row, y = H_n * x, where H_n is the n x n Hadamard
// matrix in Sylvester (natural) order: y[i] = sum_j (-1)^popcount(i & j) * x[j]. No normalization.
void solve(const float* x, float* y, int M, int n) {
    // TODO: launch your kernel(s)
}
