#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// in:  N x C x H x W floats, "NCHW": element (n, c, h, w) at ((n * C + c) * H + h) * W + w
// out: N x H x W x C floats, "NHWC": element (n, h, w, c) at ((n * H + h) * W + w) * C + c
void solve(const float* in, float* out, int N, int C, int H, int W) {
    // TODO: launch your kernel(s)
}
