#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Single-pass stream compaction with DECOUPLED LOOK-BACK (the structure of the look-back prefix sum, with
// integer counts). One block per 2048-element tile; the input is read once and only the kept elements are
// written. A tile publishes one 64-bit status word: high 32 bits = state (0 empty, 1 AGGREGATE = kept count of
// this tile only, 2 PREFIX = kept count of all tiles up to and including this one), low 32 bits = the count.
// Tiles take their number from an atomic ticket, so a tile only ever waits for tiles that have already started.
__device__ __forceinline__ unsigned long long pack(unsigned state, unsigned v) {
    return ((unsigned long long)state << 32) | v;
}

__global__ void compact(const float* input, float* out, int* count, unsigned long long* status,
                        unsigned int* counter, int N) {
    __shared__ unsigned int s_tile;
    __shared__ int s_warp[THREADS / 32];
    __shared__ int s_excl;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    unsigned int tile = s_tile;
    int base = (int)tile * TILE, first = base + t * ITEMS;
    bool full = base + TILE <= N;

    // 1. Load ITEMS consecutive elements per thread and count the kept ones.
    float v[ITEMS];
    if (full) {
        const float4* p = reinterpret_cast<const float4*>(input + first);
        float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int k = 0; k < ITEMS; ++k) v[k] = (first + k < N) ? input[first + k] : 0.0f;   // 0 is not kept
    }
    int mine = 0;
    for (int k = 0; k < ITEMS; ++k) mine += v[k] > 0.0f;

    // 2. Block-wide exclusive scan of the per-thread counts.
    int x = mine;
    for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < THREADS / 32 ? s_warp[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < THREADS / 32) s_warp[lane] = w;
    }
    __syncthreads();
    int block_total = s_warp[THREADS / 32 - 1];
    int thread_excl = (warp ? s_warp[warp - 1] : 0) + (x - mine);

    // 3. Look back: how many elements were kept in all earlier tiles?
    if (t == 0) {
        int excl = 0;
        if (tile > 0) {
            atomicExch(&status[tile], pack(1u, (unsigned)block_total));
            int j = (int)tile - 1;
            while (true) {
                unsigned long long s = *reinterpret_cast<volatile unsigned long long*>(&status[j]);
                unsigned state = (unsigned)(s >> 32);
                if (state == 0) continue;
                excl += (int)(unsigned)s;
                if (state == 2) break;
                --j;
            }
        }
        atomicExch(&status[tile], pack(2u, (unsigned)(excl + block_total)));
        s_excl = excl;
        if (base + TILE >= N) *count = excl + block_total;      // the last tile knows the grand total
    }
    __syncthreads();

    // 4. Write the kept elements of this thread one after another.
    int pos = s_excl + thread_excl;
    for (int k = 0; k < ITEMS; ++k)
        if (v[k] > 0.0f) out[pos++] = v[k];
}

void solve(const float* input, float* out, int* count, int N) {
    static unsigned long long* scratch = nullptr;   // [tiles] status words, then the ticket counter
    static size_t cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    size_t need = (size_t)(tiles + 1) * sizeof(unsigned long long);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    cudaMemset(scratch, 0, need);                   // states = 0, ticket counter = 0 (scratch survives between calls)
    compact<<<tiles, THREADS>>>(input, out, count, scratch, reinterpret_cast<unsigned int*>(scratch + tiles), N);
}
