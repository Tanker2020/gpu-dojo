#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: M x K half, B: K x N half, C: M x N half (uninitialized), all row-major device pointers.
// C[i][j] = half( sum_k float(A[i][k]) * float(B[k][j]) ), accumulated in float.
void solve(const __half* A, const __half* B, __half* C, int M, int N, int K) {
    // TODO: launch your kernel(s)
}
