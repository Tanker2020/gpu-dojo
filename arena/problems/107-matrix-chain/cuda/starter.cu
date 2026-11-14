#include <cuda_runtime.h>
#include <cstddef>

// TODO: a GEMM kernel: C (M x N) = A (M x K) * B (K x N), row-major.

// Chain product A_1 * A_2 * ... * A_k. Matrix i (1-based) has d[i-1] rows and d[i] columns, so the dims array has k+1 entries.
// h_mats: HOST pointer, the k matrices packed row-major back to back. h_dims: HOST pointer, k+1 ints.
// h_out: HOST pointer, d[0] x d[k] floats (the product). All host memory is pageable.
// The order of multiplication changes the amount of work enormously; the device budget (64 MB) is smaller than the input.
void solve(const float* h_mats, const int* h_dims, int k, float* h_out) {
    // TODO: pick a multiplication order (dynamic programming), upload matrices when needed, free what you are done with
}
