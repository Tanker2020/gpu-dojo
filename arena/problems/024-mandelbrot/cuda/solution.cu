#include <cuda_runtime.h>

// One thread per pixel. 16x16 blocks keep the pixels of a warp (two rows of 16) spatially close, so
// they tend to need similar iteration counts.
__global__ void mandelbrot_kernel(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= W || row >= H) return;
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
    counts[(size_t)row * W + col] = n;
}

void solve(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    dim3 threads(16, 16);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    mandelbrot_kernel<<<blocks, threads>>>(counts, W, H, x_min, x_max, y_min, y_max, max_iter);
}
