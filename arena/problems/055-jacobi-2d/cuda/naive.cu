#include <cuda_runtime.h>

// Naive: one kernel launch per iteration, ping-pong between two global buffers. Every iteration reads and writes the
// whole grid (8 bytes per cell) through DRAM. The destination of each launch is chosen so the last one writes `out`.
__global__ void jacobi_step(const float* src, float* dst, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t i = (size_t)y * W + x;
    if (y == 0 || y == H - 1 || x == 0 || x == W - 1) dst[i] = src[i];
    else dst[i] = 0.25f * (src[i - W] + src[i + W] + src[i - 1] + src[i + 1]);
}

void solve(const float* in, float* out, int H, int W, int T) {
    size_t bytes = (size_t)H * W * sizeof(float);
    if (T == 0) { cudaMemcpy(out, in, bytes, cudaMemcpyDeviceToDevice); return; }
    float* tmp;
    cudaMalloc(&tmp, bytes);
    dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
    const float* src = in;
    for (int t = 0; t < T; ++t) {
        float* dst = ((T - 1 - t) % 2 == 0) ? out : tmp;      // the last launch (t = T-1) writes out
        jacobi_step<<<grid, block>>>(src, dst, H, W);
        src = dst;
    }
    cudaFree(tmp);
}
