#include <cuda_runtime.h>
#include <cstdint>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Reduce-then-scan with the pair operator, in three kernels (the values are read twice).
//   1. tile_agg:   every block reduces its tile to a pair (has head, sum since the last head)
//   2. scan_aggs:  ONE block turns the pairs into the carry entering each tile (a segmented exclusive scan)
//   3. tile_scan:  every block re-reads its tile and computes the final outputs with its carry
struct Pair { float s; int f; };
__device__ __forceinline__ Pair comb(Pair l, Pair r) { Pair o; o.f = l.f | r.f; o.s = r.f ? r.s : l.s + r.s; return o; }
__device__ __forceinline__ Pair shfl_up_pair(Pair x, int o) {
    Pair y; y.s = __shfl_up_sync(0xffffffffu, x.s, o); y.f = __shfl_up_sync(0xffffffffu, x.f, o); return y;
}

// Inclusive block scan of one pair per thread. Returns the thread's inclusive pair; `total` is the whole block.
__device__ __forceinline__ Pair block_scan(Pair x, Pair* s_warp, Pair& total) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5, nw = blockDim.x / 32;
    for (int o = 1; o < 32; o <<= 1) { Pair y = shfl_up_pair(x, o); if (lane >= o) x = comb(y, x); }
    __syncthreads();
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        Pair w = lane < nw ? s_warp[lane] : Pair{0.0f, 0};
        for (int o = 1; o < 32; o <<= 1) { Pair y = shfl_up_pair(w, o); if (lane >= o) w = comb(y, w); }
        if (lane < nw) s_warp[lane] = w;
    }
    __syncthreads();
    total = s_warp[nw - 1];
    return warp ? comb(s_warp[warp - 1], x) : x;
}

__device__ __forceinline__ Pair thread_run(const float* values, const uint8_t* flags, int first, int N, float* v, int& lead) {
    Pair mine = {0.0f, 0};
    lead = ITEMS;
    float run = 0.0f;
    for (int k = 0; k < ITEMS; ++k) {
        int i = first + k;
        float val = i < N ? values[i] : 0.0f;
        bool head = (i < N && flags[i] != 0) || i == 0;
        if (head) { run = val; if (lead == ITEMS) lead = k; mine.f = 1; } else run += val;
        v[k] = run;
    }
    mine.s = run;
    return mine;
}

__global__ void tile_agg(const float* values, const uint8_t* flags, Pair* aggs, int N) {
    __shared__ Pair s_warp[THREADS / 32];
    float v[ITEMS]; int lead;
    Pair mine = thread_run(values, flags, blockIdx.x * TILE + threadIdx.x * ITEMS, N, v, lead);
    Pair total;
    block_scan(mine, s_warp, total);
    if (threadIdx.x == 0) aggs[blockIdx.x] = total;
}

// One block of 1024 threads: each thread owns a chunk of the tile aggregates. Output: carries[i] = the sum
// that flows into tile i from earlier tiles (0 if a head intervenes or there is none).
__global__ void scan_aggs(const Pair* aggs, float* carries, int n) {
    __shared__ Pair s_warp[32];
    int per = (n + blockDim.x - 1) / blockDim.x, lo = threadIdx.x * per;
    Pair mine = {0.0f, 0};
    for (int i = lo; i < lo + per && i < n; ++i) mine = comb(mine, aggs[i]);
    Pair total;
    Pair incl = block_scan(mine, s_warp, total);
    // exclusive carry into my chunk = the inclusive pair of the previous thread (published via shared memory)
    __shared__ Pair s_incl[1024];
    s_incl[threadIdx.x] = incl;
    __syncthreads();
    Pair before = threadIdx.x ? s_incl[threadIdx.x - 1] : Pair{0.0f, 0};
    Pair acc = before;
    for (int i = lo; i < lo + per && i < n; ++i) { carries[i] = acc.s; acc = comb(acc, aggs[i]); }
}

__global__ void tile_scan(const float* values, const uint8_t* flags, const float* carries, float* output, int N) {
    __shared__ Pair s_warp[THREADS / 32];
    int first = blockIdx.x * TILE + threadIdx.x * ITEMS;
    float v[ITEMS]; int lead;
    Pair mine = thread_run(values, flags, first, N, v, lead);
    Pair total;
    Pair incl = block_scan(mine, s_warp, total);
    // exclusive pair of this thread: scan inclusive of the previous thread, via shared memory
    __shared__ Pair s_incl[THREADS];
    s_incl[threadIdx.x] = incl;
    __syncthreads();
    Pair ex = threadIdx.x ? s_incl[threadIdx.x - 1] : Pair{0.0f, 0};
    float carry = ex.f ? ex.s : carries[blockIdx.x] + ex.s;
    for (int k = 0; k < ITEMS; ++k) if (first + k < N) output[first + k] = v[k] + (k < lead ? carry : 0.0f);
}

void solve(const float* values, const uint8_t* flags, float* output, int N) {
    static Pair* aggs = nullptr;
    static float* carries = nullptr;
    static int cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    if (tiles > cap) {
        if (aggs) { cudaFree(aggs); cudaFree(carries); }
        cudaMalloc(&aggs, tiles * sizeof(Pair));
        cudaMalloc(&carries, tiles * sizeof(float));
        cap = tiles;
    }
    tile_agg<<<tiles, THREADS>>>(values, flags, aggs, N);
    scan_aggs<<<1, 1024>>>(aggs, carries, tiles);
    tile_scan<<<tiles, THREADS>>>(values, flags, carries, output, N);
}
