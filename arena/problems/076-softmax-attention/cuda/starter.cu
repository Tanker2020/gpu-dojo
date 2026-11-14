#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q: M x d, K: N x d, V: N x d, output: M x d (all row-major, device pointers).
// output = softmax(Q K^T / sqrt(d)) V, with the softmax taken over each row of the M x N score matrix.
void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    // TODO: launch your kernel(s)
}
