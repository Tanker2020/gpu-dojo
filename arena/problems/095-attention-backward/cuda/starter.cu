#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Single-head attention, forward:  S = scale * Q K^T (M x N),  P = softmax over each row of S,  O = P V (M x dv),  scale = 1 / sqrt(d).
// Given dO (M x dv), the gradient of the loss with respect to O, compute (all row-major, all float):
//   dQ (M x d), dK (N x d), dV (N x dv)
// Q: M x d, K: N x d, V: N x dv. O itself is NOT given.
void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ, float* dK, float* dV, int M, int N, int d, int dv) {
    // TODO: launch your kernel(s)
}
