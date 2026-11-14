#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// input and output: N x C row-major, device pointers. gamma, beta: C floats each.
// Statistics are per column over the N rows (biased variance); out = gamma * (x - mean) / sqrt(var + eps) + beta.
void solve(const float* input, const float* gamma, const float* beta, float* output, int N, int C, float eps) {
    // TODO: launch your kernel(s)
}
