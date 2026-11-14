#include <cuda_runtime.h>

__global__ void mandelbrot_kernel(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    // TODO: compute the iteration count of this thread's pixel
}

// counts has W * H ints (row-major) and is a device pointer.
void solve(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    dim3 threads(16, 16);
    dim3 blocks((W + threads.x - 1) / threads.x, (H + threads.y - 1) / threads.y);
    mandelbrot_kernel<<<blocks, threads>>>(counts, W, H, x_min, x_max, y_min, y_max, max_iter);
}
