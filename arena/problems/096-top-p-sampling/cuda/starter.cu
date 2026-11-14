#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// w: B x V non-negative integer weights stored as floats (row total between 1 and 65536); u: B numbers in [0, 1) (multiples of 1/256); p in [0, 1] (a multiple of 1/256).
// For every row b write tok[b] = the sampled token:
//   order the tokens by (weight descending, index ascending); c_k = sum of the first k+1 weights in that order;
//   n = smallest count with c_{n-1} >= p * (row total);  Nm = c_{n-1};
//   tok[b] = the token at the first position k < n with c_k > u[b] * Nm   (strictly greater).
void solve(const float* w, const float* u, int* tok, int B, int V, float p) {
    // TODO: launch your kernel(s)
}
