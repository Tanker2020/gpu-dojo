#include <cuda_runtime.h>

// TODO: write your kernel(s). `in` is const, so allocate scratch space with cudaMalloc.

// in, out: H x W floats (row-major). Run T Jacobi iterations: every interior cell becomes the average of its four
// neighbours (from the previous iteration); border cells never change. The result (after T iterations) goes to `out`.
void solve(const float* in, float* out, int H, int W, int T) {
    // TODO: launch your kernel(s)
}
