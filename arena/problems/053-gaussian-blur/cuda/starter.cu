#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// image: H x W floats (row-major), weights: 2R+1 floats (R <= 15), out: H x W floats (uninitialized). All device pointers.
// out[y][x] = sum_{dy,dx in [-R,R]} weights[dy+R] * weights[dx+R] * image[clamp(y+dy)][clamp(x+dx)]
// where clamp() limits each coordinate to the image (clamp-to-edge).
void solve(const float* image, const float* weights, float* out, int H, int W, int R) {
    // TODO: launch your kernel(s)
}
