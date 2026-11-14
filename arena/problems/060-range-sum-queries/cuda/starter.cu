#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: N floats (integer values), L, R: Q ints each, out: Q floats (uninitialized).
// out[q] = A[L[q]] + A[L[q]+1] + ... + A[R[q]]  (inclusive), and 0 if L[q] > R[q].
void solve(const float* A, const int* L, const int* R, float* out, int N, int Q) {
    // TODO: launch your kernel(s)
}
