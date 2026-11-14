#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Range sums with the three-kernel reduce-then-scan (the input is read twice) plus the same query kernel.
// Reduce-then-scan in three kernels (12 bytes per element: the input is read twice).
//   1. tile_sums:  every block adds up its tile
//   2. scan_sums:  ONE block turns the array of tile sums into exclusive prefixes
//   3. tile_scan:  every block re-reads its tile, scans it, and adds its exclusive prefix
__device__ __forceinline__ float load_or_zero(const float* input, int i, int N) { return i < N ? input[i] : 0.0f; }

// Inclusive scan of one float per thread across the block; returns the thread's inclusive value and the block total.
__device__ __forceinline__ float block_scan(float x, float* s_warp, float& total) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();                                  // s_warp may be re-used by a second call
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        float w = lane < (int)(blockDim.x / 32) ? s_warp[lane] : 0.0f;
        for (int o = 1; o < 32; o <<= 1) {
            float y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < (int)(blockDim.x / 32)) s_warp[lane] = w;
    }
    __syncthreads();
    total = s_warp[blockDim.x / 32 - 1];
    return x + (warp ? s_warp[warp - 1] : 0.0f);
}

__global__ void tile_sums(const float* input, float* sums, int N) {
    __shared__ float s_warp[THREADS / 32];
    int base = blockIdx.x * TILE;
    float run = 0.0f;
    for (int k = 0; k < ITEMS; ++k) run += load_or_zero(input, base + k * THREADS + threadIdx.x, N);   // striped: coalesced
    float total;
    block_scan(run, s_warp, total);
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}

// One block of 1024 threads: thread t owns a contiguous chunk of the sums, scans it, and the chunk totals are scanned.
__global__ void scan_sums(float* sums, int n) {
    __shared__ float s_warp[32];
    int per = (n + blockDim.x - 1) / blockDim.x;
    int lo = threadIdx.x * per;
    float run = 0.0f;
    for (int i = lo; i < lo + per && i < n; ++i) run += sums[i];
    float total;
    float incl = block_scan(run, s_warp, total);
    float offset = incl - run;                         // exclusive prefix of my chunk
    for (int i = lo; i < lo + per && i < n; ++i) { float v = sums[i]; sums[i] = offset; offset += v; }   // exclusive scan
}

__global__ void tile_scan(const float* input, const float* prefixes, float* output, int N) {
    __shared__ float s_warp[THREADS / 32];
    int base = blockIdx.x * TILE;
    int first = base + threadIdx.x * ITEMS;
    bool full = base + TILE <= N;
    float v[ITEMS], run = 0.0f;
    if (full) {
        const float4* p = reinterpret_cast<const float4*>(input + first);
        float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int k = 0; k < ITEMS; ++k) v[k] = load_or_zero(input, first + k, N);
    }
    for (int k = 0; k < ITEMS; ++k) { run += v[k]; v[k] = run; }
    float total;
    float incl = block_scan(run, s_warp, total);
    float offset = prefixes[blockIdx.x] + (incl - run);
    for (int k = 0; k < ITEMS; ++k) v[k] += offset;
    if (full) {
        float4* q = reinterpret_cast<float4*>(output + first);
        q[0] = make_float4(v[0], v[1], v[2], v[3]);
        q[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        for (int k = 0; k < ITEMS; ++k) if (first + k < N) output[first + k] = v[k];
    }
}


__global__ void answer_queries(const float* __restrict__ P, const int* __restrict__ L, const int* __restrict__ R,
                               float* __restrict__ out, int Q) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    int l = L[q], r = R[q];
    // empty range -> 0; l == 0 has no P[l - 1]
    out[q] = l > r ? 0.0f : P[r] - (l > 0 ? P[l - 1] : 0.0f);
}

void solve(const float* A, const int* L, const int* R, float* out, int N, int Q) {
    static float* sums = nullptr;
    static int cap = 0;
    static float* P = nullptr;
    static size_t pcap = 0;
    int tiles = (N + TILE - 1) / TILE;
    if (tiles > cap) {
        if (sums) cudaFree(sums);
        cudaMalloc(&sums, tiles * sizeof(float));
        cap = tiles;
    }
    if ((size_t)N > pcap) {
        if (P) cudaFree(P);
        cudaMalloc(&P, (size_t)N * sizeof(float));
        pcap = N;
    }
    tile_sums<<<tiles, THREADS>>>(A, sums, N);
    scan_sums<<<1, 1024>>>(sums, tiles);
    tile_scan<<<tiles, THREADS>>>(A, sums, P, N);
    answer_queries<<<(Q + 255) / 256, 256>>>(P, L, R, out, Q);
}
