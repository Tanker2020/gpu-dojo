#include <cuda_runtime.h>

// Naive: one thread scans one row serially, then one thread scans one column serially. The column pass is coalesced,
// the row pass is not (the threads of a warp read 32 different rows), and with only H or W threads the GPU is
// mostly idle during each pass.
__global__ void scan_rows(const float* in, float* out, int H, int W) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= H) return;
    float run = 0.0f;
    for (int x = 0; x < W; ++x) { run += in[(size_t)y * W + x]; out[(size_t)y * W + x] = run; }
}
__global__ void scan_cols(float* out, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= W) return;
    float run = 0.0f;
    for (int y = 0; y < H; ++y) { run += out[(size_t)y * W + x]; out[(size_t)y * W + x] = run; }
}

void solve(const float* in, float* out, int H, int W) {
    scan_rows<<<(H + 127) / 128, 128>>>(in, out, H, W);
    scan_cols<<<(W + 127) / 128, 128>>>(out, H, W);
}
