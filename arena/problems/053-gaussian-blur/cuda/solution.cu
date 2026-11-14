#include <cuda_runtime.h>

// Fused separable blur. A block of 256 threads produces a 32-row x 64-column tile of the output:
//   1. load the (32 + 2R) x (64 + 2R) input tile, halo included, into shared memory, clamping coordinates while loading
//   2. horizontal pass over all 32 + 2R rows of the tile into a second shared buffer (64 columns wide)
//   3. vertical pass from that buffer straight to the output
// The input is read once (plus the halo overlap) and the output written once: ~8 bytes per pixel, no temporary image
// in global memory. The weights are in constant memory (a broadcast per warp). Shared arrays are sized from R.
#define TH 32
#define TW 64
#define MAXR 15

__constant__ float c_w[2 * MAXR + 1];

__global__ void __launch_bounds__(256) blur_fused(const float* __restrict__ image, float* __restrict__ out,
                                                 int H, int W, int R) {
    extern __shared__ float smem[];
    int th = TH + 2 * R, tw = TW + 2 * R;
    float* s_in = smem;                  // th x tw
    float* s_h = smem + th * tw;         // th x TW  (horizontally filtered)
    int tid = threadIdx.x;
    int y0 = blockIdx.y * TH, x0 = blockIdx.x * TW;

    for (int idx = tid; idx < th * tw; idx += 256) {
        int r = idx / tw, c = idx - r * tw;
        int gy = min(max(y0 - R + r, 0), H - 1);
        int gx = min(max(x0 - R + c, 0), W - 1);
        s_in[idx] = image[(size_t)gy * W + gx];
    }
    __syncthreads();
    for (int idx = tid; idx < th * TW; idx += 256) {
        int r = idx / TW, c = idx - r * TW;
        const float* p = &s_in[r * tw + c];
        float acc = 0.0f;
        for (int d = 0; d <= 2 * R; ++d) acc = fmaf(c_w[d], p[d], acc);
        s_h[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < TH * TW; idx += 256) {
        int r = idx / TW, c = idx - r * TW;
        float acc = 0.0f;
        for (int d = 0; d <= 2 * R; ++d) acc = fmaf(c_w[d], s_h[(r + d) * TW + c], acc);
        int gy = y0 + r, gx = x0 + c;
        if (gy < H && gx < W) out[(size_t)gy * W + gx] = acc;
    }
}

void solve(const float* image, const float* weights, float* out, int H, int W, int R) {
    cudaMemcpyToSymbol(c_w, weights, (size_t)(2 * R + 1) * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    dim3 grid((W + TW - 1) / TW, (H + TH - 1) / TH);
    size_t smem = ((size_t)(TH + 2 * R) * (TW + 2 * R) + (size_t)(TH + 2 * R) * TW) * sizeof(float);   // <= 48 KB for R <= 15
    blur_fused<<<grid, 256, smem>>>(image, out, H, W, R);
}
