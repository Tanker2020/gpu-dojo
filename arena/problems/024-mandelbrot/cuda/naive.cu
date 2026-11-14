#include <cuda_runtime.h>

// Flat 1D mapping: a warp is 32 consecutive pixels of ONE row (a thin strip).
__global__ void mandelbrot_kernel(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)W * H) return;
    int row = (int)(k / W), col = (int)(k % W);
    float dx = (x_max - x_min) / (float)W, dy = (y_max - y_min) / (float)H;
    float cr = x_min + ((float)col + 0.5f) * dx;
    float ci = y_min + ((float)row + 0.5f) * dy;
    float zr = 0.f, zi = 0.f;
    int n = 0;
    while (n < max_iter && zr * zr + zi * zi <= 4.0f) {
        float t = zr * zr - zi * zi + cr;
        zi = 2.0f * zr * zi + ci;
        zr = t;
        ++n;
    }
    counts[k] = n;
}

void solve(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    size_t total = (size_t)W * H;
    int threads = 256;
    mandelbrot_kernel<<<(unsigned)((total + threads - 1) / threads), threads>>>(counts, W, H, x_min, x_max, y_min, y_max, max_iter);
}
