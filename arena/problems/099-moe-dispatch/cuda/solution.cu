#include <cuda_runtime.h>

// Stable counting sort of the tokens by expert, then a row gather.  The tokens are cut into chunks of CHW = 512; ONE WARP owns a chunk.
//   1. count_kernel: each warp counts the tokens per expert of its chunk in a private shared-memory table.  The warp reads 32 expert ids at a time;
//      __match_any_sync groups the lanes that hold the same expert, the lowest lane of each group adds the group size (no atomics, so the table
//      stays exact and the work does not serialize when all tokens go to one expert).  Result: cnt[chunk][e].
//   2. scan_cols_kernel: one block per expert turns cnt[.][e] into the exclusive prefix over chunks (how many tokens of expert e come from earlier chunks);
//      offsets_kernel scans the per-expert totals into offsets[0 .. E].
//   3. scatter_kernel: each warp starts its table at offsets[e] + (earlier chunks' count) and walks its chunk again in the same order.  A token's slot is
//      table[e] + (number of lower lanes in the same group), which is exactly its rank among the earlier tokens of that expert: the grouping is stable
//      by construction.  The warp writes src[slot] and copies the rows of its 32 tokens with all lanes cooperating (float4 when H % 4 == 0).
// Memory traffic is ~ 2 * T * H * 4 bytes for the rows plus a few bytes per token for the ids.
#define WPB 8
#define CHW 512
#define MAXE 1024

__global__ void __launch_bounds__(WPB * 32) count_kernel(const int* __restrict__ expert, int* __restrict__ cnt, int T, int E, int nchunk) {
    __shared__ int sc[WPB][MAXE];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * WPB + warp;
    if (chunk >= nchunk) return;                         // whole warps leave: no block barrier below
    int* c = sc[warp];
    for (int e = lane; e < E; e += 32) c[e] = 0;
    __syncwarp();
    const int t0 = chunk * CHW, t1 = min(T, t0 + CHW);
    for (int i0 = t0; i0 < t1; i0 += 32) {
        const int i = i0 + lane;
        const bool valid = i < t1;
        const int e = valid ? expert[i] : -1;
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        if (valid && lane == __ffs(mask) - 1) c[e] += __popc(mask);
        __syncwarp();
    }
    for (int e = lane; e < E; e += 32) cnt[(size_t)chunk * E + e] = c[e];
}

__global__ void __launch_bounds__(256) scan_cols_kernel(int* __restrict__ cnt, int* __restrict__ tot, int E, int nchunk) {
    __shared__ int ws[8];
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int carry = 0;
    for (int base = 0; base < nchunk; base += 256) {
        const int c = base + tid;
        const int v = c < nchunk ? cnt[(size_t)c * E + e] : 0;
        int x = v;
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) ws[warp] = x;
        __syncthreads();
        int pre = 0, total = 0;
        for (int k = 0; k < 8; ++k) { if (k < warp) pre += ws[k]; total += ws[k]; }
        if (c < nchunk) cnt[(size_t)c * E + e] = carry + pre + x - v;
        carry += total;
        __syncthreads();
    }
    if (tid == 0) tot[e] = carry;
}

__global__ void __launch_bounds__(1024) offsets_kernel(const int* __restrict__ tot, int* __restrict__ offsets, int E) {
    __shared__ int ws[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int v = tid < E ? tot[tid] : 0;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    int pre = 0, total = 0;
    for (int k = 0; k < 32; ++k) { if (k < warp) pre += ws[k]; total += ws[k]; }
    if (tid < E) offsets[tid] = pre + x - v;
    if (tid == 0) offsets[E] = total;
}

__global__ void __launch_bounds__(WPB * 32) scatter_kernel(const float* __restrict__ x, const int* __restrict__ expert, const int* __restrict__ cnt,
                                                           const int* __restrict__ offsets, float* __restrict__ y, int* __restrict__ src, int T, int H, int E, int nchunk) {
    __shared__ int sc[WPB][MAXE];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * WPB + warp;
    if (chunk >= nchunk) return;
    int* c = sc[warp];
    for (int e = lane; e < E; e += 32) c[e] = offsets[e] + cnt[(size_t)chunk * E + e];
    __syncwarp();
    const int t0 = chunk * CHW, t1 = min(T, t0 + CHW);
    const bool vec = (H & 3) == 0;
    const int q = vec ? H >> 2 : H;                       // work items per row
    for (int i0 = t0; i0 < t1; i0 += 32) {
        const int i = i0 + lane;
        const bool valid = i < t1;
        const int e = valid ? expert[i] : -1;
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        const int slot = valid ? c[e] + __popc(mask & ((1u << lane) - 1u)) : 0;
        __syncwarp();
        if (valid && lane == __ffs(mask) - 1) c[e] += __popc(mask);
        if (valid) src[slot] = i;
        const int nv = min(32, t1 - i0);
        const int items = nv * q;
        for (int base = 0; base < items; base += 32) {
            const int idx = base + lane;
            const int j = min(idx / q, nv - 1), k = idx % q;
            const int tok = __shfl_sync(0xffffffffu, i, j), sl = __shfl_sync(0xffffffffu, slot, j);
            if (idx < items) {
                if (vec) reinterpret_cast<float4*>(y)[(size_t)sl * q + k] = reinterpret_cast<const float4*>(x)[(size_t)tok * q + k];
                else y[(size_t)sl * q + k] = x[(size_t)tok * q + k];
            }
        }
        __syncwarp();
    }
}

void solve(const float* x, const int* expert, float* y, int* src, int* offsets, int T, int H, int E) {
    const int nchunk = (T + CHW - 1) / CHW;
    int *cnt, *tot;
    cudaMalloc(&cnt, (size_t)nchunk * E * sizeof(int));
    cudaMalloc(&tot, (size_t)E * sizeof(int));
    const int blocks = (nchunk + WPB - 1) / WPB;
    count_kernel<<<blocks, WPB * 32>>>(expert, cnt, T, E, nchunk);
    scan_cols_kernel<<<E, 256>>>(cnt, tot, E, nchunk);
    offsets_kernel<<<1, 1024>>>(tot, offsets, E);
    scatter_kernel<<<blocks, WPB * 32>>>(x, expert, cnt, offsets, y, src, T, H, E, nchunk);
    cudaFree(cnt);
    cudaFree(tot);
}
