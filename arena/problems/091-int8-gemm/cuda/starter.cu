#include <cuda_runtime.h>
#include <cstdint>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// A: M x K int8, B: K x N int8, C: M x N int32, all row-major device pointers. C = A * B with exact integer arithmetic.
void solve(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    // TODO: launch your kernel(s)
}
