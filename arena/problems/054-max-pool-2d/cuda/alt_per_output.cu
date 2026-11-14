#include <cuda_runtime.h>

// One thread per output element, 2D thread blocks over (OW, OH) and blockIdx.z over the N*C planes, so no
// integer divisions per element. The window is clamped to the image ONCE (h0..h1, w0..w1), which also makes
// the padding "-infinity" for free: clipped taps are never visited, and every window keeps >= 1 real pixel
// because P <= K - 1.
__global__ void maxpool_kernel(const float* __restrict__ input, float* __restrict__ out,
                               int H, int W, int K, int S, int P, int OH, int OW) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= OH || j >= OW) return;
    size_t plane = blockIdx.z;
    int h0 = max(i * S - P, 0), h1 = min(i * S - P + K, H);
    int w0 = max(j * S - P, 0), w1 = min(j * S - P + K, W);
    const float* src = input + plane * H * W;
    float best = -INFINITY;
    for (int y = h0; y < h1; ++y) {
        const float* row = src + (size_t)y * W;
        for (int x = w0; x < w1; ++x) best = fmaxf(best, row[x]);
    }
    out[(plane * OH + i) * OW + j] = best;
}

void solve(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P) {
    int OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
    dim3 block(32, 8);
    dim3 grid((OW + block.x - 1) / block.x, (OH + block.y - 1) / block.y, N * C);
    maxpool_kernel<<<grid, block>>>(input, out, H, W, K, S, P, OH, OW);
}
