#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q, K, V: S x d, output: S x d (all row-major, device pointers).
// output[i] = softmax over j <= i of (Q[i] . K[j] / sqrt(d)), applied to the rows V[j].
void solve(const float* Q, const float* K, const float* V, float* output, int S, int d) {
    // TODO: launch your kernel(s)
}
