#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x, residual, sum_out, out: M x N floats (row-major). weight: N floats.
//   sum_out[r][j] = x[r][j] + residual[r][j]                      (the new residual stream: the next layer needs it)
//   out[r][j]     = sum_out[r][j] * rsqrt(mean_j(sum_out[r][j]^2) + eps) * weight[j]
void solve(const float* x, const float* residual, const float* weight, float* sum_out, float* out, int M, int N, float eps) {
    // TODO: launch your kernel(s)
}
