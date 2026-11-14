#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc, but not O(S^2) of it.

// Q, K, V, output: S x 64 (head dimension d = 64, row-major, device pointers). lse: S floats.
// causal = 0: row i attends to all S keys; causal = 1: only to keys j <= i.
// output[i] = softmax_j(Q[i] . K[j] / 8) V,  lse[i] = log sum_j exp(Q[i] . K[j] / 8)  (same set of j).
void solve(const float* Q, const float* K, const float* V, float* output, float* lse, int S, int causal) {
    // TODO: launch your kernel(s)
}
