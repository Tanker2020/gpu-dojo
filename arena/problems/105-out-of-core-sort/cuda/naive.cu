#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <cstdlib>

#include <utility>
#include <vector>
#include <cstring>
// ---- an LSD radix sort of up to 16M uint32 on the device: 8 passes of 4 bits, tiles of 4096 keys ----
#define RS_TILE 4096
#define RS_THREADS 256

__device__ __forceinline__ int rs_digit(uint32_t k, int shift) { return (k >> shift) & 15; }

// hist[d * nblocks + b] = number of keys with digit d in tile b
__global__ void rs_count(const uint32_t* keys, int n, int shift, uint32_t* hist, int nblocks) {
    __shared__ uint32_t c[16];
    if (threadIdx.x < 16) c[threadIdx.x] = 0;
    __syncthreads();
    int base = blockIdx.x * RS_TILE;
    for (int i = base + threadIdx.x; i < min(base + RS_TILE, n); i += RS_THREADS) atomicAdd(&c[rs_digit(keys[i], shift)], 1u);
    __syncthreads();
    if (threadIdx.x < 16) hist[threadIdx.x * nblocks + blockIdx.x] = c[threadIdx.x];
}

// exclusive scan of `len` values in place, ONE block of 1024 threads, each thread owns a contiguous slice
__global__ void rs_scan(uint32_t* a, int len) {
    __shared__ uint32_t sums[1024];
    int per = (len + 1023) / 1024;
    int lo = min(threadIdx.x * per, len), hi = min(lo + per, len);
    uint32_t s = 0;
    for (int i = lo; i < hi; ++i) { uint32_t v = a[i]; a[i] = s; s += v; }
    sums[threadIdx.x] = s;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {                       // Hillis-Steele inclusive scan of the slice sums
        uint32_t v = threadIdx.x >= o ? sums[threadIdx.x - o] : 0;
        __syncthreads();
        sums[threadIdx.x] += v;
        __syncthreads();
    }
    uint32_t add = threadIdx.x ? sums[threadIdx.x - 1] : 0;
    for (int i = lo; i < hi; ++i) a[i] += add;
}

// Stable scatter. Thread t owns 16 consecutive keys of the tile, so (thread, k) order == key order.
__global__ void rs_scatter(const uint32_t* in, uint32_t* out, int n, int shift, const uint32_t* offs, int nblocks) {
    __shared__ uint32_t cnt[16][RS_THREADS];
    int t = threadIdx.x, base = blockIdx.x * RS_TILE + t * 16;
    for (int d = 0; d < 16; ++d) cnt[d][t] = 0;                // bank = t % 32: conflict-free
    uint32_t key[16];
    int rank[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = base + k;
        key[k] = i < n ? in[i] : 0;
        if (i < n) { int d = rs_digit(key[k], shift); rank[k] = cnt[d][t]++; }
    }
    __syncthreads();
    // exclusive scan of every row (digit) across the 256 threads: warp w handles rows w and w + 8
    int w = t >> 5, lane = t & 31;
    for (int r = 0; r < 2; ++r) {
        int d = w + 8 * r;
        uint32_t v[8], s = 0;
        for (int j = 0; j < 8; ++j) { v[j] = cnt[d][lane * 8 + j]; s += v[j]; }
        uint32_t inc = s;
        for (int o = 1; o < 32; o <<= 1) { uint32_t x = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += x; }
        uint32_t run = inc - s;
        for (int j = 0; j < 8; ++j) { cnt[d][lane * 8 + j] = run; run += v[j]; }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = base + k;
        if (i < n) {
            int d = rs_digit(key[k], shift);
            out[offs[d * nblocks + blockIdx.x] + cnt[d][t] + rank[k]] = key[k];
        }
    }
}

// Sorts a[0..len) ascending using tmp[0..len) as the other half of a ping-pong. hist: 16 * ceil(len / 4096) uint32.
static void gpu_sort(uint32_t* a, uint32_t* tmp, int len, uint32_t* hist, cudaStream_t s) {
    int nb = (len + RS_TILE - 1) / RS_TILE;
    uint32_t *src = a, *dst = tmp;
    for (int pass = 0; pass < 8; ++pass) {
        int shift = pass * 4;
        rs_count<<<nb, RS_THREADS, 0, s>>>(src, len, shift, hist, nb);
        rs_scan<<<1, 1024, 0, s>>>(hist, 16 * nb);
        rs_scatter<<<nb, RS_THREADS, 0, s>>>(src, dst, len, shift, hist, nb);
        std::swap(src, dst);
    }                                       // 8 passes: the result is back in `a`
}

// ---- host side ----
// Design 1: sort 16M-key runs on the GPU one after the other (a single stream, strictly sequential), keep the
// sorted runs in place in h_data, then merge them on the CPU with std::merge (log2(K) rounds over all the data).
static const long long RUN = 16LL << 20;

void solve(uint32_t* h_data, long long n) {
    long long runlen = std::min(RUN, n);
    int nb = (int)((runlen + RS_TILE - 1) / RS_TILE);
    uint32_t *a, *b, *hist;
    cudaMalloc(&a, runlen * 4);
    cudaMalloc(&b, runlen * 4);
    cudaMalloc(&hist, 16 * nb * 4);
    for (long long off = 0; off < n; off += RUN) {
        long long len = std::min(RUN, n - off);
        cudaMemcpy(a, h_data + off, len * 4, cudaMemcpyHostToDevice);
        gpu_sort(a, b, (int)len, hist, 0);
        cudaMemcpy(h_data + off, a, len * 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(a); cudaFree(b); cudaFree(hist);
    if (n <= RUN) return;
    // CPU merge ladder
    uint32_t* scratch = (uint32_t*)malloc(n * 4);
    uint32_t *src = h_data, *dst = scratch;
    for (long long w = RUN; w < n; w *= 2) {
        for (long long lo = 0; lo < n; lo += 2 * w) {
            long long mid = std::min(lo + w, n), hi = std::min(lo + 2 * w, n);
            std::merge(src + lo, src + mid, src + mid, src + hi, dst + lo);
        }
        std::swap(src, dst);
    }
    if (src != h_data) memcpy(h_data, src, n * 4);
    free(scratch);
}
