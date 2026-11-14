#include <cuda_runtime.h>

// The textbook radix sort: ONE bit per pass, 32 passes. Each pass is a stable partition (keys whose bit is 0 first, then keys
// whose bit is 1), built from a count kernel, a scan of the per-block counts and a scatter kernel.
#define BLOCK 1024

__global__ void count_zeros(const unsigned int* in, int N, int bit, unsigned int* blockcnt) {
    __shared__ unsigned int ws[32];
    int i = blockIdx.x * BLOCK + threadIdx.x;
    bool z = i < N && ((in[i] >> bit) & 1u) == 0;
    unsigned int c = __popc(__ballot_sync(0xffffffffu, z));
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) { unsigned int s = 0; for (int w = 0; w < 32; ++w) s += ws[w]; blockcnt[blockIdx.x] = s; }
}

// one block: exclusive scan of n counts in place, total goes to *total
__global__ void scan_counts(unsigned int* cnt, int n, unsigned int* total) {
    __shared__ unsigned int ws[32];
    int t = threadIdx.x;
    int per = (n + BLOCK - 1) / BLOCK, lo = t * per, hi = min(n, lo + per);
    unsigned int s = 0;
    for (int i = lo; i < hi; ++i) s += cnt[i];
    unsigned int x = s;
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if ((t & 31) >= o) x += y; }
    if ((t & 31) == 31) ws[t >> 5] = x;
    __syncthreads();
    unsigned int before = 0;
    for (int w = 0; w < (t >> 5); ++w) before += ws[w];
    unsigned int run = before + x - s;
    for (int i = lo; i < hi; ++i) { unsigned int c = cnt[i]; cnt[i] = run; run += c; }
    if (t == BLOCK - 1) *total = run;
}

__global__ void scatter(const unsigned int* in, unsigned int* out, int N, int bit, const unsigned int* blockcnt, const unsigned int* total) {
    __shared__ unsigned int ws[32];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int i = blockIdx.x * BLOCK + t;
    bool ok = i < N;
    unsigned int k = ok ? in[i] : 0;
    bool z = ok && ((k >> bit) & 1u) == 0;
    unsigned int m = __ballot_sync(0xffffffffu, z);
    if (lane == 0) ws[w] = __popc(m);
    __syncthreads();
    unsigned int before = 0;
    for (int q = 0; q < w; ++q) before += ws[q];
    unsigned int zeros_before = before + __popc(m & ((1u << lane) - 1u));      // zeros in this block before me
    if (!ok) return;
    unsigned int dest;
    if (z) dest = blockcnt[blockIdx.x] + zeros_before;
    else dest = *total + (blockIdx.x * BLOCK + t - blockcnt[blockIdx.x] - zeros_before);   // ones before me, globally
    out[dest] = k;
}

void solve(const unsigned int* input, unsigned int* output, int N) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    unsigned int *tmp, *cnt, *total;
    cudaMalloc(&tmp, (size_t)N * 4);
    cudaMalloc(&cnt, (size_t)blocks * 4);
    cudaMalloc(&total, 4);
    const unsigned int* src = input;
    for (int bit = 0; bit < 32; ++bit) {
        unsigned int* dst = (bit & 1) ? output : tmp;      // pass 0 writes tmp ... pass 31 writes output
        count_zeros<<<blocks, BLOCK>>>(src, N, bit, cnt);
        scan_counts<<<1, BLOCK>>>(cnt, blocks, total);
        scatter<<<blocks, BLOCK>>>(src, dst, N, bit, cnt, total);
        src = dst;
    }
    cudaFree(tmp); cudaFree(cnt); cudaFree(total);
}
