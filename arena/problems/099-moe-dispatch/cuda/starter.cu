#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// MoE token dispatch.  x: T x H floats (row i = token i).  expert: T ints, each in [0, E).
// Group the tokens by expert, experts in increasing order, and inside an expert in their ORIGINAL order (a stable grouping):
//   offsets[e] = number of tokens with expert < e   (E + 1 ints, offsets[0] = 0, offsets[E] = T)
//   src[slot]  = original index of the token placed at position `slot` (T ints)
//   y row `slot` = x row src[slot]                  (T x H floats)
void solve(const float* x, const int* expert, float* y, int* src, int* offsets, int T, int H, int E) {
    // TODO: launch your kernel(s)
}
