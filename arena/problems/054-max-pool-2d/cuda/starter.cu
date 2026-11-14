#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// input: N x C x H x W floats (row-major, NCHW), out: N x C x OH x OW floats (uninitialized), with
// OH = (H + 2P - K) / S + 1, OW = (W + 2P - K) / S + 1. Square K x K windows, stride S, padding P (padding is ignored, like -inf).
void solve(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P) {
    // TODO: launch your kernel(s)
}
