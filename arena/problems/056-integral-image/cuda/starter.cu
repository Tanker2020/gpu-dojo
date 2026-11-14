#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// in, out: H x W floats (row-major). out[y][x] = sum of in[y'][x'] for all y' <= y, x' <= x (inclusive).
void solve(const float* in, float* out, int H, int W) {
    // TODO: launch your kernel(s)
}
