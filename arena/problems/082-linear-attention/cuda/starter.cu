#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q, K, V, output: H x S x d, row-major device pointers (H independent heads), d <= 64.
// phi(x) = x + 1 if x > 0, exp(x) otherwise  (that is elu(x) + 1, always positive).
// output[h][i] = sum_{j<=i} (phi(Q[i]) . phi(K[j])) V[j] / (sum_{j<=i} phi(Q[i]) . phi(K[j]) + 1e-6)
void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d) {
    // TODO: launch your kernel(s)
}
