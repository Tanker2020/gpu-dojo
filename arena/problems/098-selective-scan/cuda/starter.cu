#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Selective state-space scan (Mamba, without the gate).  Row-major layouts:
//   u, delta, y: (batch, seq, dim)     Bm, Cm: (batch, seq, nstate)     A: (dim, nstate)     Dskip: (dim)
// For every b, d, s and t = 0 .. seq-1, with h = 0 before t = 0:
//   h[b][d][s] = exp(delta[b][t][d] * A[d][s]) * h[b][d][s] + delta[b][t][d] * Bm[b][t][s] * u[b][t][d]
//   y[b][t][d] = sum over s of Cm[b][t][s] * h[b][d][s]  +  Dskip[d] * u[b][t][d]
void solve(const float* u, const float* delta, const float* A, const float* Bm, const float* Cm, const float* Dskip, float* y,
           int batch, int seq, int dim, int nstate) {
    // TODO: launch your kernel(s)
}
