#include <cuda_runtime.h>
#include <stdint.h>

// Bitmask NMS (the scheme of Detectron's / torchvision's CUDA kernels) with a tiled scan, in four steps:
//  1. rank: position of every box in the visiting order (score descending, index ascending) = the number of boxes that come before it, counted with
//     a tiled all-pairs comparison.  No sort is needed; order[rank] = index.
//  2. gather the boxes into visiting order.
//  3. mask kernel: for every box i (a row, in visiting order) and every group of 64 later boxes (a column word), one 64-bit word whose bit q says
//     "box i suppresses box 64*c + q" (only for c >= i / 64, and only for later boxes).  This is the part that is parallel: N^2 / 2 independent IoU tests.
//  4. scan (one block): walk the tiles of 64 boxes in order.  `removed` (one bit per box) is already complete for the tile when we reach it.  One thread
//     resolves the 64 boxes of the tile in registers (box q is kept if its bit is not set; a kept box sets the bits of its mask word), then all threads
//     OR the mask rows of the tile's kept boxes into the `removed` words of the later tiles.  Finally the kept ones are compacted in visiting order.
// IoU > thr is tested as inter > thr * union with exact float arithmetic (coordinates are small integers, thr a multiple of 1/16).
#define MAXW 512

__device__ __forceinline__ bool suppresses(float4 a, float4 b, float thr) {
    const float w = fmaxf(0.f, fminf(a.z, b.z) - fmaxf(a.x, b.x));
    const float h = fmaxf(0.f, fminf(a.w, b.w) - fmaxf(a.y, b.y));
    const float inter = w * h;
    const float uni = (a.z - a.x) * (a.w - a.y) + (b.z - b.x) * (b.w - b.y) - inter;
    return inter > thr * uni;
}

__global__ void rank_kernel(const float* __restrict__ scores, int* __restrict__ order, int N) {
    __shared__ float tile[256];
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float si = i < N ? scores[i] : 0.f;
    int r = 0;
    for (int j0 = 0; j0 < N; j0 += 256) {
        const int j = j0 + threadIdx.x;
        tile[threadIdx.x] = j < N ? scores[j] : -INFINITY;
        __syncthreads();
        const int lim = min(256, N - j0);
#pragma unroll 8
        for (int q = 0; q < lim; ++q) {
            const float sj = tile[q];
            r += (sj > si) || (sj == si && j0 + q < i);
        }
        __syncthreads();
    }
    if (i < N) order[r] = i;
}

__global__ void gather_kernel(const float* __restrict__ boxes, const int* __restrict__ order, float4* __restrict__ sb, int N) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < N) sb[k] = *reinterpret_cast<const float4*>(boxes + 4 * (size_t)order[k]);
}

__global__ void __launch_bounds__(64) mask_kernel(const float4* __restrict__ sb, uint64_t* __restrict__ mask, int N, int W, float thr) {
    const int c = blockIdx.x, r = blockIdx.y;
    if (c < r) return;
    __shared__ float4 cb[64];
    const int t = threadIdx.x, i = r * 64 + t;
    cb[t] = (c * 64 + t < N) ? sb[c * 64 + t] : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (i >= N) return;
    const float4 bi = sb[i];
    uint64_t bits = 0;
    const int jmax = min(64, N - c * 64);
    for (int q = 0; q < jmax; ++q)
        if (c * 64 + q > i && suppresses(bi, cb[q], thr)) bits |= (uint64_t)1 << q;
    mask[(size_t)i * W + c] = bits;
}

__global__ void __launch_bounds__(1024) scan_kernel(const uint64_t* __restrict__ mask, const int* __restrict__ order, int* __restrict__ keep, int* __restrict__ count, int N, int W) {
    __shared__ uint64_t removed[MAXW], keepbits[MAXW], diag[64];
    __shared__ int offs[MAXW + 1];
    const int tid = threadIdx.x;
    for (int w = tid; w < W; w += 1024) { removed[w] = 0; keepbits[w] = 0; }
    __syncthreads();
    uint64_t next_diag = (tid < 64 && tid < N) ? mask[(size_t)tid * W] : 0;      // the diagonal word of the next tile is fetched one tile ahead
    for (int t = 0; t < W; ++t) {
        if (tid < 64) diag[tid] = next_diag;
        __syncthreads();
        if (tid == 0) {
            uint64_t rem = removed[t], kb = 0;
            const int nb = min(64, N - t * 64);
            for (int q = 0; q < nb; ++q)
                if (!((rem >> q) & 1)) { kb |= (uint64_t)1 << q; rem |= diag[q]; }
            keepbits[t] = kb;
        }
        __syncthreads();
        const uint64_t kb = keepbits[t];
        if (tid < 64) next_diag = (t + 1 < W && (t + 1) * 64 + tid < N) ? mask[(size_t)((t + 1) * 64 + tid) * W + t + 1] : 0;
        // 4 groups of 256 threads: group g takes every 4th kept row of the tile; word w is owned by the 256 threads (tid & 255) of all groups
        {
            const int g = tid >> 8;
            uint64_t m = kb;
            for (int skip = 0; skip < g && m; ++skip) m &= m - 1;
            for (int w = t + 1 + (tid & 255); w < W; w += 256) {
                uint64_t acc = 0, mm = m;
                while (mm) {                                   // batches of 4 independent loads, so that their latencies overlap
                    uint64_t v[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        v[u] = 0;
                        if (mm) {
                            v[u] = mask[(size_t)(t * 64 + __ffsll((long long)mm) - 1) * W + w];
                            mm &= mm - 1; if (mm) mm &= mm - 1; if (mm) mm &= mm - 1; if (mm) mm &= mm - 1;
                        }
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) acc |= v[u];
                }
                if (acc) atomicOr(reinterpret_cast<unsigned long long*>(&removed[w]), (unsigned long long)acc);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int s = 0;
        for (int t = 0; t < W; ++t) { offs[t] = s; s += __popcll(keepbits[t]); }
        offs[W] = s;
        count[0] = s;
    }
    __syncthreads();
    for (int t = tid; t < W; t += 1024) {
        int o = offs[t];
        for (uint64_t m = keepbits[t]; m; m &= m - 1) keep[o++] = order[t * 64 + __ffsll((long long)m) - 1];
    }
    for (int i = offs[W] + tid; i < N; i += 1024) keep[i] = -1;
}

void solve(const float* boxes, const float* scores, int* keep, int* count, int N, float thr) {
    const int W = (N + 63) / 64;
    int* order;
    float4* sb;
    uint64_t* mask;
    cudaMalloc(&order, (size_t)N * sizeof(int));
    cudaMalloc(&sb, (size_t)N * sizeof(float4));
    cudaMalloc(&mask, (size_t)N * W * sizeof(uint64_t));
    rank_kernel<<<(N + 255) / 256, 256>>>(scores, order, N);
    gather_kernel<<<(N + 255) / 256, 256>>>(boxes, order, sb, N);
    mask_kernel<<<dim3(W, W), 64>>>(sb, mask, N, W, thr);
    scan_kernel<<<1, 1024>>>(mask, order, keep, count, N, W);
    cudaFree(order);
    cudaFree(sb);
    cudaFree(mask);
}
