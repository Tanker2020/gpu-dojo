#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x, y: batch x C x L floats (x[(b * C + c) * L + t]).  w: C x K floats (w[c * K + j]).  bias: C floats.
//   y[b][c][t] = bias[c] + sum_{j=0}^{K-1} w[c][j] * x[b][c][t - (K - 1) + j]      (x[b][c][t'] = 0 for t' < 0)
// The LAST tap w[c][K-1] multiplies the current sample x[b][c][t]; the first tap sees the oldest one.
void solve(const float* x, const float* w, const float* bias, float* y, int batch, int C, int L, int K) {
    // TODO: launch your kernel(s)
}
