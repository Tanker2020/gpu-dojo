#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// dy, x, dx: N x D (row-major); gamma, dgamma, dbeta: D.  LayerNorm over the last axis, per row i:
//   mean = average of x[i][*],  var = average of (x[i][j] - mean)^2,  rstd = 1 / sqrt(var + eps),  xhat[j] = (x[i][j] - mean) * rstd,  y[j] = gamma[j] * xhat[j] + beta[j].
// Given the gradient dy of the loss with respect to y, compute (all float):
//   dx[i][j]  = rstd * (g[j] - mean(g) - xhat[j] * mean(g * xhat)),  where g[j] = dy[i][j] * gamma[j]  (means over the D elements of row i)
//   dgamma[j] = sum over all rows i of dy[i][j] * xhat[i][j]
//   dbeta[j]  = sum over all rows i of dy[i][j]
void solve(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    // TODO: launch your kernel(s)
}
