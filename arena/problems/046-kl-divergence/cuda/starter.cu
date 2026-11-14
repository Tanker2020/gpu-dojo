#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// P, Q: N x C row-major floats (each row a probability distribution), out: N floats (uninitialized). All device pointers.
// out[i] = sum_j P[i][j] * ln(P[i][j] / Q[i][j]), where terms with P[i][j] == 0 contribute 0.
void solve(const float* P, const float* Q, float* out, int N, int C) {
    // TODO: launch your kernel(s)
}
