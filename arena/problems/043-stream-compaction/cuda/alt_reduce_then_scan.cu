#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Reduce-then-scan compaction, three kernels, no flag array:
//   1. tile_count:  every block counts the kept elements of its tile
//   2. scan_counts: ONE block turns the tile counts into the number of kept elements before each tile
//   3. tile_write:  every block re-reads its tile, scans the flags locally and writes the kept elements
// The input is read twice (8 bytes) plus the kept elements are written.
__device__ __forceinline__ int block_scan_excl(int mine, int* s_warp, int& total) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5, nw = blockDim.x / 32;
    int x = mine;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < nw ? s_warp[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, w, o); if (lane >= o) w += y; }
        if (lane < nw) s_warp[lane] = w;
    }
    __syncthreads();
    total = s_warp[nw - 1];
    return (warp ? s_warp[warp - 1] : 0) + (x - mine);
}

__device__ __forceinline__ void load_tile(const float* input, int first, int N, float* v) {
    for (int k = 0; k < ITEMS; ++k) v[k] = (first + k < N) ? input[first + k] : 0.0f;
}

__global__ void tile_count(const float* input, int* counts, int N) {
    __shared__ int s_warp[THREADS / 32];
    float v[ITEMS];
    load_tile(input, blockIdx.x * TILE + threadIdx.x * ITEMS, N, v);
    int mine = 0;
    for (int k = 0; k < ITEMS; ++k) mine += v[k] > 0.0f;
    int total;
    block_scan_excl(mine, s_warp, total);
    if (threadIdx.x == 0) counts[blockIdx.x] = total;
}

__global__ void scan_counts(int* counts, int n, int* count) {
    __shared__ int s_warp[32];
    int per = (n + blockDim.x - 1) / blockDim.x, lo = threadIdx.x * per;
    int run = 0;
    for (int i = lo; i < lo + per && i < n; ++i) run += counts[i];
    int total;
    int offset = block_scan_excl(run, s_warp, total);
    for (int i = lo; i < lo + per && i < n; ++i) { int v = counts[i]; counts[i] = offset; offset += v; }
    if (threadIdx.x == 0) *count = total;
}

__global__ void tile_write(const float* input, const int* offsets, float* out, int N) {
    __shared__ int s_warp[THREADS / 32];
    int first = blockIdx.x * TILE + threadIdx.x * ITEMS;
    float v[ITEMS];
    load_tile(input, first, N, v);
    int mine = 0;
    for (int k = 0; k < ITEMS; ++k) mine += v[k] > 0.0f;
    int total;
    int pos = offsets[blockIdx.x] + block_scan_excl(mine, s_warp, total);
    for (int k = 0; k < ITEMS; ++k) if (v[k] > 0.0f) out[pos++] = v[k];
}

void solve(const float* input, float* out, int* count, int N) {
    static int* counts = nullptr;
    static int cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    if (tiles > cap) {
        if (counts) cudaFree(counts);
        cudaMalloc(&counts, tiles * sizeof(int));
        cap = tiles;
    }
    tile_count<<<tiles, THREADS>>>(input, counts, N);
    scan_counts<<<1, 1024>>>(counts, tiles, count);
    tile_write<<<tiles, THREADS>>>(input, counts, out, N);
}
