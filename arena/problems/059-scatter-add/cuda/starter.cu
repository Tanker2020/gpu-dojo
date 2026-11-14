#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// idx: N ints in [0, M), val: N floats, out: M floats (IN/OUT: it already holds values).
// For every i: out[idx[i]] += val[i]. Several i may share one idx, so the updates must be atomic.
void solve(const int* idx, const float* val, float* out, int N, int M) {
    // TODO: launch your kernel(s)
}
