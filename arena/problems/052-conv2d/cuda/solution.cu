#include <cuda_runtime.h>

// Tiled convolution. A block of 16 x 16 threads produces a 16 x 64 tile of outputs (each thread: 4 adjacent
// outputs in a row). The (16 + KH - 1) x (64 + KW - 1) image tile it needs, halo included, is loaded ONCE into
// dynamic shared memory with coalesced row reads; the weights live in constant memory (copied device to device
// before the launch), so a warp reads each weight as a broadcast. The inner loop slides a 4-wide register window
// along the shared row: one shared load per 4 FMAs.
#define TH 16
#define TW 64
#define MAXK 31

__constant__ float c_kern[MAXK * MAXK];

__global__ void __launch_bounds__(256) conv2d_kernel(const float* __restrict__ image, float* __restrict__ out,
                                                    int H, int W, int KH, int KW) {
    extern __shared__ float tile[];
    int OH = H - KH + 1, OW = W - KW + 1;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int y0 = blockIdx.y * TH, x0 = blockIdx.x * TW;
    int th = TH + KH - 1, tw = TW + KW - 1;
    int pitch = tw + 1;
    // 1. cooperative, coalesced load of the tile (zero outside the image; those values only feed outputs that are not stored)
    for (int idx = tid; idx < th * tw; idx += 256) {
        int r = idx / tw, c = idx - r * tw;
        int gy = y0 + r, gx = x0 + c;
        tile[r * pitch + c] = (gy < H && gx < W) ? image[(size_t)gy * W + gx] : 0.0f;
    }
    __syncthreads();
    // 2. four adjacent outputs per thread
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int v = 0; v < KH; ++v) {
        const float* row = &tile[(ty + v) * pitch + tx * 4];
        float w0 = row[0], w1 = row[1], w2 = row[2], w3 = row[3];
        for (int u = 0; u < KW; ++u) {
            float k = c_kern[v * KW + u];
            acc0 = fmaf(w0, k, acc0); acc1 = fmaf(w1, k, acc1); acc2 = fmaf(w2, k, acc2); acc3 = fmaf(w3, k, acc3);
            w0 = w1; w1 = w2; w2 = w3; w3 = row[u + 4];             // slide the window by one pixel
        }
    }
    int oy = y0 + ty, ox = x0 + tx * 4;
    if (oy < OH) {
        float* o = &out[(size_t)oy * OW + ox];
        if (ox < OW) o[0] = acc0;
        if (ox + 1 < OW) o[1] = acc1;
        if (ox + 2 < OW) o[2] = acc2;
        if (ox + 3 < OW) o[3] = acc3;
    }
}

void solve(const float* image, const float* kern, float* out, int H, int W, int KH, int KW) {
    cudaMemcpyToSymbol(c_kern, kern, (size_t)KH * KW * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    int OH = H - KH + 1, OW = W - KW + 1;
    dim3 block(16, 16), grid((OW + TW - 1) / TW, (OH + TH - 1) / TH);
    size_t smem = (size_t)(TH + KH - 1) * (TW + KW) * sizeof(float);       // pitch = TW + KW
    conv2d_kernel<<<grid, block, smem>>>(image, out, H, W, KH, KW);
}
