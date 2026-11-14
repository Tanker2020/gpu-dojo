#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// a, b: N floats. h[t] = a[t] * h[t-1] + b[t] with h[-1] = 0 (so h[0] = b[0]).
void solve(const float* a, const float* b, float* h, int N) {
    // TODO: launch your kernel(s)
}
