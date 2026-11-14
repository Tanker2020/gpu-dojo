#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q, K, V, output: H x S x d, row-major device pointers (H independent heads).
// Causal sliding window: query i attends to the W most recent keys, itself included: j = max(0, i-W+1) .. i.
void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d, int W) {
    // TODO: launch your kernel(s)
}
