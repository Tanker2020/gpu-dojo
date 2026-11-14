#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// image: H x W floats, kern: KH x KW floats (KH, KW <= 31), out: (H-KH+1) x (W-KW+1) floats (uninitialized).
// All row-major device pointers. out[i][j] = sum_{u,v} image[i+u][j+v] * kern[u][v]   (valid mode, no flipping).
void solve(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    // TODO: launch your kernel(s)
}
