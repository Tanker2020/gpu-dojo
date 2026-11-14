#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: batch x (M x K), B: batch x (K x N), C: batch x (M x N), all row-major, matrices stored back to back.
// All device pointers. C[b] = A[b] * B[b] for every b.
void solve(const float* A, const float* B, float* C, int batch, int M, int N, int K) {
    // TODO: launch your kernel(s)
}
