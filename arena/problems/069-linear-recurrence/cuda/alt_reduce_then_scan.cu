#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Reduce-then-scan: (1) every tile computes its aggregate affine map, (2) one block scans the aggregates into the
// carry-in of every tile, (3) every tile re-reads a and b, scans locally and starts from its carry. No look-back and no
// inter-block waiting, at the price of reading a and b twice: 8 + 8 + 4 = 20 bytes per element instead of 12.
struct Aff { float A, B; };
__device__ __forceinline__ Aff then(Aff first, Aff second) { return {second.A * first.A, second.A * first.B + second.B}; }

__device__ __forceinline__ void load8(const float* a, const float* b, int first, int N, float* av, float* bv) {
    for (int k = 0; k < ITEMS; ++k) { bool ok = first + k < N; av[k] = ok ? a[first + k] : 1.0f; bv[k] = ok ? b[first + k] : 0.0f; }
}

// inclusive block scan of one Aff per thread; returns the exclusive prefix of the thread, and the block total
__device__ __forceinline__ Aff block_excl(Aff run, Aff* s_warp, Aff* total) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    Aff x = run;
    for (int o = 1; o < 32; o <<= 1) {
        Aff y = {__shfl_up_sync(0xffffffffu, x.A, o), __shfl_up_sync(0xffffffffu, x.B, o)};
        if (lane >= o) x = then(y, x);
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        Aff w = lane < THREADS / 32 ? s_warp[lane] : Aff{1.0f, 0.0f};
        for (int o = 1; o < 8; o <<= 1) {
            Aff y = {__shfl_up_sync(0xffffffffu, w.A, o), __shfl_up_sync(0xffffffffu, w.B, o)};
            if (lane >= o) w = then(y, w);
        }
        if (lane < THREADS / 32) s_warp[lane] = w;
    }
    __syncthreads();
    *total = s_warp[THREADS / 32 - 1];
    Aff before_warp = warp ? s_warp[warp - 1] : Aff{1.0f, 0.0f};
    Aff in_warp = {__shfl_up_sync(0xffffffffu, x.A, 1), __shfl_up_sync(0xffffffffu, x.B, 1)};
    if (lane == 0) in_warp = {1.0f, 0.0f};
    return then(before_warp, in_warp);
}

__global__ void tile_totals(const float* a, const float* b, Aff* totals, int N) {
    __shared__ Aff s_warp[THREADS / 32];
    int first = blockIdx.x * TILE + threadIdx.x * ITEMS;
    float av[ITEMS], bv[ITEMS];
    load8(a, b, first, N, av, bv);
    Aff run = {1.0f, 0.0f};
    for (int k = 0; k < ITEMS; ++k) run = then(run, Aff{av[k], bv[k]});
    Aff total;
    block_excl(run, s_warp, &total);
    if (threadIdx.x == 0) totals[blockIdx.x] = total;
}

// ONE block: thread t owns a contiguous chunk of tiles. Result: carry[k] = h at the end of tile k-1.
__global__ void scan_totals(Aff* totals, float* carry, int n) {
    __shared__ Aff s_warp[THREADS / 32];
    int per = (n + THREADS - 1) / THREADS, lo = threadIdx.x * per;
    Aff run = {1.0f, 0.0f};
    for (int i = lo; i < lo + per && i < n; ++i) run = then(run, totals[i]);
    Aff total;
    Aff ex = block_excl(run, s_warp, &total);
    float c = ex.B;
    for (int i = lo; i < lo + per && i < n; ++i) { carry[i] = c; c = totals[i].A * c + totals[i].B; }
}

__global__ void final_scan(const float* a, const float* b, float* h, const float* carry, int N) {
    __shared__ Aff s_warp[THREADS / 32];
    int first = blockIdx.x * TILE + threadIdx.x * ITEMS;
    float av[ITEMS], bv[ITEMS];
    load8(a, b, first, N, av, bv);
    Aff run = {1.0f, 0.0f}, loc[ITEMS];
    for (int k = 0; k < ITEMS; ++k) { run = then(run, Aff{av[k], bv[k]}); loc[k] = run; }
    Aff total;
    Aff ex = block_excl(run, s_warp, &total);
    float hin = ex.A * carry[blockIdx.x] + ex.B;
    for (int k = 0; k < ITEMS; ++k) if (first + k < N) h[first + k] = loc[k].A * hin + loc[k].B;
}

void solve(const float* a, const float* b, float* h, int N) {
    int tiles = (N + TILE - 1) / TILE;
    Aff* totals;
    float* carry;
    cudaMalloc(&totals, (size_t)tiles * sizeof(Aff));
    cudaMalloc(&carry, (size_t)tiles * sizeof(float));
    tile_totals<<<tiles, THREADS>>>(a, b, totals, N);
    scan_totals<<<1, THREADS>>>(totals, carry, tiles);
    final_scan<<<tiles, THREADS>>>(a, b, h, carry, N);
    cudaFree(totals); cudaFree(carry);
}
