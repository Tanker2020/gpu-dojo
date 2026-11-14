#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x: N floats. out: N - W + 1 floats, out[i] = max(x[i], x[i + 1], ..., x[i + W - 1]).
void solve(const float* x, float* out, int N, int W) {
    // TODO: launch your kernel(s)
}
