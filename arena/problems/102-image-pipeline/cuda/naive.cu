#include <cuda_runtime.h>
#include <cstdint>

#define CLAMP(v, lo, hi) min(max((v), (lo)), (hi))

// Four separate kernels, one per stage, each with its own full-size device buffer (still no host round trips).
__global__ void k_gray(const uint8_t* rgb, uint8_t* gray, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) gray[i] = (uint8_t)((77 * rgb[3 * i] + 150 * rgb[3 * i + 1] + 29 * rgb[3 * i + 2]) >> 8);
}
__global__ void k_blur(const uint8_t* gray, uint8_t* blur, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const int w[5] = {1, 4, 6, 4, 1};
    int s = 0;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
            s += w[dy + 2] * w[dx + 2] * gray[(size_t)CLAMP(y + dy, 0, H - 1) * W + CLAMP(x + dx, 0, W - 1)];
    blur[(size_t)y * W + x] = (uint8_t)((s + 128) >> 8);
}
__global__ void k_sobel(const uint8_t* blur, uint16_t* mag, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto B = [&](int yy, int xx) { return (int)blur[(size_t)CLAMP(yy, 0, H - 1) * W + CLAMP(xx, 0, W - 1)]; };
    int gx = (B(y - 1, x + 1) + 2 * B(y, x + 1) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y, x - 1) + B(y + 1, x - 1));
    int gy = (B(y + 1, x - 1) + 2 * B(y + 1, x) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y - 1, x) + B(y - 1, x + 1));
    mag[(size_t)y * W + x] = (uint16_t)(abs(gx) + abs(gy));
}
__global__ void k_thresh(const uint16_t* mag, uint8_t* out, size_t n, int T) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = mag[i] > T ? 255 : 0;
}

void solve(const uint8_t* h_rgb, uint8_t* h_out, int H, int W, int T) {
    size_t n = (size_t)H * W;
    uint8_t *d_rgb, *d_gray, *d_blur, *d_out;
    uint16_t* d_mag;
    cudaMalloc(&d_rgb, 3 * n); cudaMalloc(&d_gray, n); cudaMalloc(&d_blur, n);
    cudaMalloc(&d_mag, n * sizeof(uint16_t)); cudaMalloc(&d_out, n);
    cudaMemcpy(d_rgb, h_rgb, 3 * n, cudaMemcpyHostToDevice);
    k_gray<<<(unsigned)((n + 255) / 256), 256>>>(d_rgb, d_gray, n);
    dim3 blk(16, 16), grd((W + 15) / 16, (H + 15) / 16);
    k_blur<<<grd, blk>>>(d_gray, d_blur, H, W);
    k_sobel<<<grd, blk>>>(d_blur, d_mag, H, W);
    k_thresh<<<(unsigned)((n + 255) / 256), 256>>>(d_mag, d_out, n, T);
    cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost);
    cudaFree(d_rgb); cudaFree(d_gray); cudaFree(d_blur); cudaFree(d_mag); cudaFree(d_out);
}
