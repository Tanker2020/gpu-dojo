#include <cuda_runtime.h>

// Naive: one thread per output element over a flat index. The index is split into (plane, i, j) with two
// divisions, and every window tap tests both coordinates against the image.
__global__ void maxpool_flat(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P, int OH, int OW) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * C * OH * OW;
    if (idx >= total) return;
    int j = (int)(idx % OW);
    int i = (int)((idx / OW) % OH);
    size_t plane = idx / ((size_t)OW * OH);
    float best = -INFINITY;
    for (int u = 0; u < K; ++u)
        for (int v = 0; v < K; ++v) {
            int y = i * S - P + u, x = j * S - P + v;
            if (y >= 0 && y < H && x >= 0 && x < W) best = fmaxf(best, input[(plane * H + y) * W + x]);
        }
    out[idx] = best;
}

void solve(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P) {
    int OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
    size_t total = (size_t)N * C * OH * OW;
    maxpool_flat<<<(unsigned)((total + 255) / 256), 256>>>(input, out, N, C, H, W, K, S, P, OH, OW);
}
