#include <cuda_runtime.h>

// LSD radix sort, 8 bits per pass, the classic THREE-KERNEL pass ("reduce, scan, scatter"):
//   1. count: every tile of 4096 keys writes its 256 digit counts into a digit-major table counts[digit][tile];
//   2. scan: an exclusive scan of that whole table gives, for every (digit, tile), the output position of the tile's first key
//      with that digit (digit-major order = all keys with a smaller digit first, then earlier tiles first);
//   3. scatter: every tile ranks its keys again (warp match), reorders through shared memory and writes runs of equal digits.
// The input is read twice per pass (count and scatter) and the table is written and read a few times, which is the price of not
// using a look-back; compare with the single-kernel version in solution.cu.
#define THREADS 256
#define ITEMS 16
#define WARPS (THREADS / 32)
#define CHUNK (32 * ITEMS)
#define TILE (WARPS * CHUNK)


__global__ void count_tiles(const unsigned int* __restrict__ in, int N, int shift, unsigned int* counts, int tiles) {
    __shared__ unsigned int h[256];
    h[threadIdx.x] = 0;
    __syncthreads();
    size_t base = (size_t)blockIdx.x * TILE;
    for (int i = threadIdx.x; i < TILE; i += THREADS)
        if (base + i < (size_t)N) atomicAdd(&h[(in[base + i] >> shift) & 255u], 1u);
    __syncthreads();
    counts[(size_t)threadIdx.x * tiles + blockIdx.x] = h[threadIdx.x];
}

// scan of n = 256 * tiles counts: phase 1, every block scans 4096 entries and records its sum
__global__ void scan_blocks(unsigned int* a, int n, unsigned int* sums) {
    __shared__ unsigned int ws[32];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    size_t b = (size_t)blockIdx.x * 4096 + t * 4;
    unsigned int v[4], s = 0;
    for (int k = 0; k < 4; ++k) { v[k] = b + k < (size_t)n ? a[b + k] : 0; s += v[k]; }
    unsigned int x = s;
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    unsigned int before = 0;
    for (int q = 0; q < w; ++q) before += ws[q];
    unsigned int run = before + x - s;
    for (int k = 0; k < 4; ++k) { if (b + k < (size_t)n) a[b + k] = run; run += v[k]; }
    if (t == 1023) sums[blockIdx.x] = run;
}
// phase 2: one block scans the block sums
__global__ void scan_sums(unsigned int* sums, int n) {
    __shared__ unsigned int ws[32];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    unsigned int v = t < n ? sums[t] : 0, x = v;
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    unsigned int before = 0;
    for (int q = 0; q < w; ++q) before += ws[q];
    if (t < n) sums[t] = before + x - v;
}
// phase 3: add the scanned block sums
__global__ void add_sums(unsigned int* a, int n, const unsigned int* sums) {
    size_t i = (size_t)blockIdx.x * 4096 + threadIdx.x * 4;
    unsigned int add = sums[blockIdx.x];
    for (int k = 0; k < 4; ++k) if (i + k < (size_t)n) a[i + k] += add;
}

__global__ void __launch_bounds__(THREADS)
scatter(const unsigned int* __restrict__ in, unsigned int* __restrict__ out, int N, int shift, const unsigned int* __restrict__ table, int tiles) {
    __shared__ unsigned int wcnt[WARPS][256];
    __shared__ unsigned int tstart[256];
    __shared__ unsigned int sorted[TILE];
    __shared__ unsigned int wsum[WARPS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned int tile = blockIdx.x;
    for (int i = t; i < WARPS * 256; i += THREADS) (&wcnt[0][0])[i] = 0;
    __syncthreads();
    const size_t base = (size_t)tile * TILE + warp * CHUNK;
    unsigned int key[ITEMS], rnk[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        size_t idx = base + i * 32 + lane;
        bool ok = idx < (size_t)N;
        key[i] = ok ? in[idx] : 0u;
        unsigned int d = ok ? (key[i] >> shift) & 255u : 0xFFFFFFFFu;
        unsigned int peers = __match_any_sync(0xffffffffu, d);
        unsigned int below = __popc(peers & ((1u << lane) - 1u));
        unsigned int old = 0;
        int leader = __ffs(peers) - 1;
        if (ok && lane == leader) { old = wcnt[warp][d]; wcnt[warp][d] = old + __popc(peers); }
        old = __shfl_sync(0xffffffffu, old, leader);
        rnk[i] = old + below;
        __syncwarp();
    }
    __syncthreads();
    unsigned int run = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) { unsigned int c = wcnt[w][t]; wcnt[w][t] = run; run += c; }
    unsigned int total = run;
    unsigned int x = total;
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    unsigned int before = 0;
    for (int w = 0; w < warp; ++w) before += wsum[w];
    tstart[t] = before + x - total;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        size_t idx = base + i * 32 + lane;
        if (idx < (size_t)N) { unsigned int d = (key[i] >> shift) & 255u; sorted[tstart[d] + wcnt[warp][d] + rnk[i]] = key[i]; }
    }
    __syncthreads();
    int tile_n = (int)min((long long)TILE, (long long)N - (long long)tile * TILE);
    for (int q = t; q < tile_n; q += THREADS) {
        unsigned int k = sorted[q];
        unsigned int d = (k >> shift) & 255u;
        out[table[(size_t)d * tiles + tile] + (q - tstart[d])] = k;
    }
}

void solve(const unsigned int* input, unsigned int* output, int N) {
    int tiles = (N + TILE - 1) / TILE;
    int n = 256 * tiles, sblocks = (n + 4095) / 4096;
    unsigned int *tmp, *table, *sums;
    cudaMalloc(&tmp, (size_t)N * 4);
    cudaMalloc(&table, (size_t)n * 4);
    cudaMalloc(&sums, (size_t)sblocks * 4);
    const unsigned int* src = input;
    unsigned int* dst[4] = {tmp, output, tmp, output};
    for (int p = 0; p < 4; ++p) {
        count_tiles<<<tiles, THREADS>>>(src, N, 8 * p, table, tiles);
        scan_blocks<<<sblocks, 1024>>>(table, n, sums);
        scan_sums<<<1, 1024>>>(sums, sblocks);
        add_sums<<<sblocks, 1024>>>(table, n, sums);
        scatter<<<tiles, THREADS>>>(src, dst[p], N, 8 * p, table, tiles);
        src = dst[p];
    }
    cudaFree(tmp); cudaFree(table); cudaFree(sums);
}
