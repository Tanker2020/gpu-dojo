#include <cuda_runtime.h>

// Row-reuse max pooling. A thread owns one output COLUMN and R consecutive output rows. It walks the input rows
// that these R windows cover once; for every input row it first takes the maximum over the horizontal window
// [w0, w1) (K loads), and then folds that single number into every one of the R outputs whose window contains the row.
// With S < K a row belongs to up to K / S windows, so the horizontal work is shared instead of repeated, and every
// pixel is loaded about K / S times less often. The window is clamped to the image once (padding = -infinity), and
// P <= K - 1 guarantees that every window has at least one real pixel.
#define R 8

__global__ void maxpool_rows(const float* __restrict__ input, float* __restrict__ out,
                             int H, int W, int K, int S, int P, int OH, int OW) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= OW) return;
    size_t plane = blockIdx.z;
    int i0 = (blockIdx.y * blockDim.y + threadIdx.y) * R;
    if (i0 >= OH) return;
    int w0 = max(j * S - P, 0), w1 = min(j * S - P + K, W);
    int lo = i0 * S - P;                                  // first input row of output row i0 (may be negative)
    int hi = min(lo + (R - 1) * S + K, H);                // one past the last input row of output row i0 + R - 1
    const float* src = input + plane * H * W;
    float best[R];
#pragma unroll
    for (int r = 0; r < R; ++r) best[r] = -INFINITY;
    for (int y = max(lo, 0); y < hi; ++y) {
        const float* row = src + (size_t)y * W;
        float hm = -INFINITY;
        for (int x = w0; x < w1; ++x) hm = fmaxf(hm, row[x]);
        int off = y - lo;                                 // window r holds rows [r*S, r*S + K) relative to lo
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (off >= r * S && off < r * S + K) best[r] = fmaxf(best[r], hm);
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (i0 + r < OH) out[(plane * OH + i0 + r) * OW + j] = best[r];
}

void solve(const float* input, float* out, int N, int C, int H, int W, int K, int S, int P) {
    int OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
    dim3 block(32, 4);
    dim3 grid((OW + block.x - 1) / block.x, (OH + block.y * R - 1) / (block.y * R), N * C);
    maxpool_rows<<<grid, block>>>(input, out, H, W, K, S, P, OH, OW);
}
