#include <cuda_runtime.h>

// Two separable passes through global memory: a horizontal kernel writes a temporary image, a vertical kernel
// reads it. 2(2R+1) taps per pixel (the big win over the 2D loops), but the temporary image is written and read
// back: 16 bytes of traffic per pixel instead of 8.
__global__ void blur_horizontal(const float* image, const float* weights, float* tmp, int H, int W, int R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d) acc += weights[d + R] * image[(size_t)y * W + min(max(x + d, 0), W - 1)];
    tmp[(size_t)y * W + x] = acc;
}
__global__ void blur_vertical(const float* tmp, const float* weights, float* out, int H, int W, int R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d) acc += weights[d + R] * tmp[(size_t)min(max(y + d, 0), H - 1) * W + x];
    out[(size_t)y * W + x] = acc;
}

void solve(const float* image, const float* weights, float* out, int H, int W, int R) {
    static float* tmp = nullptr;
    static size_t cap = 0;
    size_t n = (size_t)H * W;
    if (n > cap) {
        if (tmp) cudaFree(tmp);
        cudaMalloc(&tmp, n * sizeof(float));
        cap = n;
    }
    dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
    blur_horizontal<<<grid, block>>>(image, weights, tmp, H, W, R);
    blur_vertical<<<grid, block>>>(tmp, weights, out, H, W, R);
}
