#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: M x K, B: K x N, C: M x N (in/out), all row-major device pointers.
// C = alpha * A * B + beta * C   (if beta == 0 the old contents of C are not read).
void solve(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta) {
    // TODO: launch your kernel(s)
}
