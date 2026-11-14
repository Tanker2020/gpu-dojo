#include <cuda_runtime.h>

// Naive: apply the 2D formula literally. One thread per pixel, (2R+1)^2 taps, each tap clamps both coordinates
// and reads the pixel and two weights from global memory. For R = 15 that is 961 taps (and as many clamps)
// per output pixel, instead of 62 multiplications for the two 1D passes.
__global__ void blur2d_naive(const float* image, const float* weights, float* out, int H, int W, int R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int dy = -R; dy <= R; ++dy) {
        int yy = min(max(y + dy, 0), H - 1);
        for (int dx = -R; dx <= R; ++dx) {
            int xx = min(max(x + dx, 0), W - 1);
            acc += weights[dy + R] * weights[dx + R] * image[(size_t)yy * W + xx];
        }
    }
    out[(size_t)y * W + x] = acc;
}

void solve(const float* image, const float* weights, float* out, int H, int W, int R) {
    dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
    blur2d_naive<<<grid, block>>>(image, weights, out, H, W, R);
}
