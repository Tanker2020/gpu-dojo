#include <cuda_runtime.h>
#include <cstdint>

#define CLAMP(v, lo, hi) min(max((v), (lo)), (hi))

// Stage 1: RGB -> gray.  Consecutive threads read consecutive pixels (3 bytes each).
__global__ void k_gray(const uint8_t* rgb, uint8_t* gray, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) gray[i] = (uint8_t)((77 * rgb[3 * i] + 150 * rgb[3 * i + 1] + 29 * rgb[3 * i + 2]) >> 8);
}

// Stage 2: 5x5 binomial blur straight from the gray image (25 taps; the window is cached by L1/L2).
__global__ void k_blur(const uint8_t* gray, uint8_t* blur, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const int w[5] = {1, 4, 6, 4, 1};
    int s = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* row = gray + (size_t)CLAMP(y + dy, 0, H - 1) * W;
        int r = 0;
        for (int dx = -2; dx <= 2; ++dx) r += w[dx + 2] * row[CLAMP(x + dx, 0, W - 1)];
        s += w[dy + 2] * r;
    }
    blur[(size_t)y * W + x] = (uint8_t)((s + 128) >> 8);
}

// Stages 3+4 fused: Sobel magnitude and threshold; only the 0/255 result is written.
__global__ void k_sobel_thresh(const uint8_t* blur, uint8_t* out, int H, int W, int T) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto B = [&](int yy, int xx) { return (int)blur[(size_t)CLAMP(yy, 0, H - 1) * W + CLAMP(xx, 0, W - 1)]; };
    int gx = (B(y - 1, x + 1) + 2 * B(y, x + 1) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y, x - 1) + B(y + 1, x - 1));
    int gy = (B(y + 1, x - 1) + 2 * B(y + 1, x) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y - 1, x) + B(y - 1, x + 1));
    out[(size_t)y * W + x] = (abs(gx) + abs(gy)) > T ? 255 : 0;
}

void solve(const uint8_t* h_rgb, uint8_t* h_out, int H, int W, int T) {
    size_t n = (size_t)H * W;
    uint8_t *d_rgb = nullptr, *d_gray = nullptr, *d_blur = nullptr, *d_out = nullptr;
    cudaMalloc(&d_rgb, 3 * n);
    cudaMalloc(&d_gray, n);
    cudaMalloc(&d_blur, n);
    cudaMalloc(&d_out, n);
    cudaMemcpy(d_rgb, h_rgb, 3 * n, cudaMemcpyHostToDevice);        // the only upload
    k_gray<<<(unsigned)((n + 255) / 256), 256>>>(d_rgb, d_gray, n);
    dim3 blk(32, 8), grd((W + 31) / 32, (H + 7) / 8);
    k_blur<<<grd, blk>>>(d_gray, d_blur, H, W);                      // intermediates never leave the GPU
    k_sobel_thresh<<<grd, blk>>>(d_blur, d_out, H, W, T);
    cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost);            // the only download
    cudaFree(d_rgb); cudaFree(d_gray); cudaFree(d_blur); cudaFree(d_out);
}
