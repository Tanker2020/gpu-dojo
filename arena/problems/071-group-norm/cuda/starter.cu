#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x, y: N x C x S floats (x[(n * C + c) * S + s]).  gamma, beta: C floats.  G groups of C / G consecutive channels (G divides C).
// For every sample n and group g, the group is the contiguous block of (C / G) * S elements; with its biased mean and variance:
//   y = (x - mean) / sqrt(var + eps) * gamma[c] + beta[c]       (c = the channel of the element)
void solve(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    // TODO: launch your kernel(s)
}
