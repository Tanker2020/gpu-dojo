#include <cuda_runtime.h>

// Sorting floats = sorting 32-bit integers after ONE bit trick. For a float f with bit pattern u (as an unsigned integer):
//   key = (u >> 31) ? ~u : (u | 0x80000000)        (negative numbers: flip every bit; non-negative: flip the sign bit)
// Compared as unsigned integers, the keys have exactly the order of the floats (-inf < ... < -0.0 < +0.0 < ... < +inf, denormals
// included). The raw bits u would be wrong: every negative float has a larger u than every positive one, and among negatives a
// larger magnitude has a LARGER u. The transform is applied while loading in the first pass and undone while storing in the
// last pass, so it costs no extra memory traffic.
// The radix sort itself is the single-kernel-per-pass version from problem 84 (8 bits per pass, decoupled look-back):
//   1. one histogram kernel counts all four digits of every key in a single read of the input;
//   2. each pass is ONE kernel: a tile of 4096 keys is ranked locally (warp-level match), the tile finds out where its
//      keys of each digit start in the output with a DECOUPLED LOOK-BACK over the previous tiles (no separate scan pass),
//      reorders the keys through shared memory and writes them in runs of equal digits.
// Every pass moves 4 bytes in and 4 bytes out per key; the passes are stable, which is what makes LSD radix sort work.
#define THREADS 256
#define ITEMS 16
#define WARPS (THREADS / 32)
#define CHUNK (32 * ITEMS)               // keys per warp
#define TILE (WARPS * CHUNK)             // 4096 keys per block
#define FLAG_AGG 0x40000000u             // "this tile's own count for the digit"
#define FLAG_INC 0x80000000u             // "count of the digit over this tile and all earlier ones"
#define VAL_MASK 0x3FFFFFFFu

__device__ __forceinline__ unsigned int to_key(unsigned int u) { return (u >> 31) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ unsigned int from_key(unsigned int k) { return (k >> 31) ? (k & 0x7FFFFFFFu) : ~k; }

__global__ void histograms(const unsigned int* __restrict__ in, int N, unsigned int* hist /* [4][256] */) {
    __shared__ unsigned int h[4][256];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) (&h[0][0])[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        unsigned int k = to_key(in[i]);
        atomicAdd(&h[0][k & 255], 1u);
        atomicAdd(&h[1][(k >> 8) & 255], 1u);
        atomicAdd(&h[2][(k >> 16) & 255], 1u);
        atomicAdd(&h[3][k >> 24], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) atomicAdd(&hist[i], (&h[0][0])[i]);
}

// exclusive scan of the four 256-bin histograms (one block per digit position)
__global__ void scan_hist(unsigned int* hist) {
    __shared__ unsigned int ws[WARPS];
    unsigned int* h = hist + blockIdx.x * 256;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned int v = h[t], x = v;
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    unsigned int before = 0;
    for (int w = 0; w < warp; ++w) before += ws[w];
    h[t] = before + x - v;
}

__global__ void __launch_bounds__(THREADS)
sweep(const unsigned int* __restrict__ in, unsigned int* __restrict__ out, int N, int shift, bool fwd, bool inv,
      const unsigned int* __restrict__ gstart, unsigned int* lookback, unsigned int* counter) {
    __shared__ unsigned int wcnt[WARPS][256];        // per-warp digit counts, later: exclusive prefix over warps
    __shared__ unsigned int tstart[256];             // start of each digit inside the sorted tile
    __shared__ unsigned int bdest[256];              // output position of the tile's first key of each digit
    __shared__ unsigned int sorted[TILE];
    __shared__ unsigned int wsum[WARPS];
    __shared__ unsigned int s_tile;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    if (t == 0) s_tile = atomicAdd(counter, 1u);     // tiles are numbered in the order blocks START: look-back cannot deadlock
    for (int i = t; i < WARPS * 256; i += THREADS) (&wcnt[0][0])[i] = 0;
    __syncthreads();
    const unsigned int tile = s_tile;
    const size_t base = (size_t)tile * TILE + warp * CHUNK;

    // 1. load (coalesced: lane-consecutive), rank inside the warp's chunk. Order inside the chunk is (item, lane).
    unsigned int key[ITEMS], rnk[ITEMS];
    int nvalid = 0;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        size_t idx = base + i * 32 + lane;
        bool ok = idx < (size_t)N;
        key[i] = ok ? (fwd ? to_key(in[idx]) : in[idx]) : 0u;
        unsigned int d = ok ? (key[i] >> shift) & 255u : 0xFFFFFFFFu;     // an impossible digit marks "no key"
        unsigned int peers = __match_any_sync(0xffffffffu, d);
        unsigned int below = __popc(peers & ((1u << lane) - 1u));
        unsigned int old = 0;
        int leader = __ffs(peers) - 1;
        if (ok && lane == leader) { old = wcnt[warp][d]; wcnt[warp][d] = old + __popc(peers); }
        old = __shfl_sync(0xffffffffu, old, leader);
        rnk[i] = old + below;
        nvalid += ok;
        __syncwarp();
    }
    __syncthreads();

    // 2. thread t = digit t: exclusive prefix over the warps, tile total, look-back.
    unsigned int run = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) { unsigned int c = wcnt[w][t]; wcnt[w][t] = run; run += c; }
    unsigned int total = run;
    volatile unsigned int* lb = lookback;
    unsigned int prefix = 0;
    if (tile == 0) {
        lb[t] = FLAG_INC | total;
    } else {
        lb[(size_t)tile * 256 + t] = FLAG_AGG | total;
        __threadfence();
        int j = (int)tile - 1;
        while (true) {
            unsigned int v = lb[(size_t)j * 256 + t];
            if (v == 0) continue;                      // predecessor has not published this digit yet
            prefix += v & VAL_MASK;
            if (v & FLAG_INC) break;
            --j;
        }
        lb[(size_t)tile * 256 + t] = FLAG_INC | (prefix + total);
    }
    bdest[t] = gstart[t] + prefix;

    // 3. exclusive scan of the tile totals -> tstart
    {
        unsigned int x = total;
        for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[warp] = x;
        __syncthreads();
        unsigned int before = 0;
        for (int w = 0; w < warp; ++w) before += wsum[w];
        tstart[t] = before + x - total;
    }
    __syncthreads();

    // 4. place every key at its sorted position inside the tile
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        size_t idx = base + i * 32 + lane;
        if (idx < (size_t)N) {
            unsigned int d = (key[i] >> shift) & 255u;
            sorted[tstart[d] + wcnt[warp][d] + rnk[i]] = key[i];
        }
    }
    __syncthreads();

    // 5. write the tile out: consecutive threads write consecutive sorted positions, runs of one digit are contiguous
    int tile_n = (int)min((long long)TILE, (long long)N - (long long)tile * TILE);
    for (int q = t; q < tile_n; q += THREADS) {
        unsigned int k = sorted[q];
        unsigned int d = (k >> shift) & 255u;
        out[bdest[d] + (q - tstart[d])] = inv ? from_key(k) : k;
    }
}

void solve(const float* input_f, float* output_f, int N) {
    const unsigned int* input = reinterpret_cast<const unsigned int*>(input_f);
    unsigned int* output = reinterpret_cast<unsigned int*>(output_f);
    static void* scratch = nullptr;
    static size_t cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    size_t keys_bytes = ((size_t)N * 4 + 255) / 256 * 256;
    size_t lb_bytes = (size_t)tiles * 256 * 4;
    size_t need = keys_bytes + lb_bytes + 4096 + 64;
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    unsigned int* tmp = static_cast<unsigned int*>(scratch);
    unsigned int* lookback = reinterpret_cast<unsigned int*>(static_cast<char*>(scratch) + keys_bytes);
    unsigned int* hist = reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(lookback) + lb_bytes);
    unsigned int* counter = hist + 1024;

    cudaMemset(hist, 0, 4096);
    int hblocks = (N + 4095) / 4096; if (hblocks > 1024) hblocks = 1024;
    histograms<<<hblocks, 256>>>(input, N, hist);
    scan_hist<<<4, 256>>>(hist);

    const unsigned int* src = input;
    unsigned int* dst[4] = {tmp, output, tmp, output};
    for (int p = 0; p < 4; ++p) {
        cudaMemsetAsync(lookback, 0, lb_bytes);
        cudaMemsetAsync(counter, 0, 4);
        sweep<<<tiles, THREADS>>>(src, dst[p], N, 8 * p, p == 0, p == 3, hist + 256 * p, lookback, counter);
        src = dst[p];
    }
}
