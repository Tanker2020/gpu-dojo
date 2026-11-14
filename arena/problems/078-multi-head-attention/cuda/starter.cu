#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q, K, V, output: B x H x S x d, row-major (element (b, h, i, c) at ((b*H + h)*S + i)*d + c).
// lens: B ints in [1, S]. In sequence b only the keys 0 .. lens[b]-1 exist (the rest is padding).
void solve(const float* Q, const float* K, const float* V, const int* lens, float* output,
           int B, int H, int S, int d) {
    // TODO: launch your kernel(s)
}
