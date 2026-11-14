#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: M x K half, B: K x N half, C: M x N float, all row-major device pointers. C = A * B, products accumulated in float (not half).
void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // TODO: launch your kernel(s)
}
