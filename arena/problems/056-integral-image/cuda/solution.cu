#include <cuda_runtime.h>

// Two passes. Pass 1: one block per row scans the row in chunks of 512 (warp scan with shuffles, warp totals in
// shared memory, a running carry between chunks); reads are coalesced. Pass 2: the column scan, in place on `out`.
// A block owns 32 adjacent columns and splits them into 16 row chunks (threadIdx.y). Each thread sums its chunk,
// the 16 chunk sums of a column become offsets in shared memory, and each thread then scans its chunk again,
// starting from its offset. A warp always reads 32 neighbouring floats of one row, so every access is coalesced,
// and 16 chunks give the GPU enough independent work even when W is small.
#define RT 512
#define CY 16

__global__ void scan_rows(const float* __restrict__ in, float* __restrict__ out, int W) {
    __shared__ float s_warp[RT / 32];
    __shared__ float s_carry;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* src = in + (size_t)blockIdx.x * W;
    float* dst = out + (size_t)blockIdx.x * W;
    if (t == 0) s_carry = 0.0f;
    __syncthreads();
    for (int base = 0; base < W; base += RT) {
        int x = base + t;
        float v = x < W ? src[x] : 0.0f;
        for (int o = 1; o < 32; o <<= 1) {
            float y = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += y;
        }
        if (lane == 31) s_warp[warp] = v;
        __syncthreads();
        float off = s_carry;
        for (int w = 0; w < warp; ++w) off += s_warp[w];
        if (x < W) dst[x] = v + off;
        __syncthreads();
        if (t == RT - 1) s_carry = off + v;           // the last thread's inclusive value plus its offset is the chunk end
        __syncthreads();
    }
}

__global__ void scan_cols(float* __restrict__ out, int H, int W) {
    __shared__ float s_sum[CY][32];
    int x = blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
    int chunk = (H + CY - 1) / CY;
    int r0 = ty * chunk, r1 = min(r0 + chunk, H);
    float sum = 0.0f;
    if (x < W)
        for (int r = r0; r < r1; ++r) sum += out[(size_t)r * W + x];
    s_sum[ty][threadIdx.x] = sum;
    __syncthreads();
    float run = 0.0f;
    for (int k = 0; k < ty; ++k) run += s_sum[k][threadIdx.x];
    if (x < W)
        for (int r = r0; r < r1; ++r) { run += out[(size_t)r * W + x]; out[(size_t)r * W + x] = run; }
}

void solve(const float* in, float* out, int H, int W) {
    scan_rows<<<H, RT>>>(in, out, W);
    scan_cols<<<(W + 31) / 32, dim3(32, CY)>>>(out, H, W);
}
