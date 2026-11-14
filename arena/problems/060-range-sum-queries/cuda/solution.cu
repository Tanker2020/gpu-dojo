#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8                      // consecutive elements per thread
#define TILE (THREADS * ITEMS)       // 2048 elements per block

// Range sums = prefix sums + two lookups per query. Step 1 is the single-pass scan with DECOUPLED LOOK-BACK of Prefix Sum:
// Single-pass scan with DECOUPLED LOOK-BACK. One block per tile; the input is read once, the output written
// once (8 bytes per element). Every tile publishes one 64-bit status word:
//     high 32 bits: flag (0 = nothing yet, 1 = AGGREGATE = sum of this tile only, 2 = PREFIX = sum of
//                   everything up to and including this tile), low 32 bits: the float value.
// Value and flag travel in one aligned 64-bit store, so a reader never sees one without the other.
// Tiles take their number from an atomic ticket, so every tile that has a predecessor has a predecessor that
// has ALREADY started: the look-back below can wait for it without deadlock.
__device__ __forceinline__ unsigned long long pack(unsigned flag, float v) {
    return ((unsigned long long)flag << 32) | __float_as_uint(v);
}

__global__ void scan_lookback(const float* input, float* output, unsigned long long* status, unsigned int* counter, int N) {
    __shared__ unsigned int s_tile;
    __shared__ float s_warp[THREADS / 32];
    __shared__ float s_excl;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    unsigned int tile = s_tile;
    int base = (int)tile * TILE;
    int first = base + t * ITEMS;
    bool full = base + TILE <= N;

    // 1. Load ITEMS consecutive elements per thread (float4 x 2 when the whole tile is inside the array).
    float v[ITEMS];
    if (full) {
        const float4* p = reinterpret_cast<const float4*>(input + first);
        float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int k = 0; k < ITEMS; ++k) v[k] = (first + k < N) ? input[first + k] : 0.0f;
    }

    // 2. Scan the run inside the thread, then scan the thread totals across the block.
    float run = 0.0f;
    for (int k = 0; k < ITEMS; ++k) { run += v[k]; v[k] = run; }
    float x = run;
    for (int o = 1; o < 32; o <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        float w = lane < THREADS / 32 ? s_warp[lane] : 0.0f;
        for (int o = 1; o < 32; o <<= 1) {
            float y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < THREADS / 32) s_warp[lane] = w;
    }
    __syncthreads();
    float block_total = s_warp[THREADS / 32 - 1];
    float thread_excl = (warp ? s_warp[warp - 1] : 0.0f) + (x - run);

    // 3. Look back: find the sum of everything before this tile.
    if (t == 0) {
        float excl = 0.0f;
        if (tile > 0) {
            atomicExch(&status[tile], pack(1u, block_total));          // AGGREGATE: others may use my total
            int j = (int)tile - 1;
            while (true) {
                unsigned long long s = *reinterpret_cast<volatile unsigned long long*>(&status[j]);
                unsigned flag = (unsigned)(s >> 32);
                if (flag == 0) continue;                                // predecessor not finished: wait
                excl += __uint_as_float((unsigned)s);
                if (flag == 2) break;                                   // PREFIX: it already contains everything before it
                --j;                                                    // AGGREGATE: keep walking back
            }
        }
        atomicExch(&status[tile], pack(2u, excl + block_total));        // PREFIX: tiles after me can stop here
        s_excl = excl;
    }
    __syncthreads();

    // 4. Add the offsets and store.
    float offset = s_excl + thread_excl;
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
    static unsigned long long* scratch = nullptr;   // [tiles] status words, then the ticket counter
    static size_t cap = 0;
    static float* P = nullptr;                       // inclusive prefix sums of A
    static size_t pcap = 0;
    int tiles = (N + TILE - 1) / TILE;
    size_t need = (size_t)(tiles + 1) * sizeof(unsigned long long);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    if ((size_t)N > pcap) {
        if (P) cudaFree(P);
        cudaMalloc(&P, (size_t)N * sizeof(float));
        pcap = N;
    }
    cudaMemset(scratch, 0, need);                   // flags = 0, counter = 0 (scratch is reused between calls)
    scan_lookback<<<tiles, THREADS>>>(A, P, scratch, reinterpret_cast<unsigned int*>(scratch + tiles), N);
    answer_queries<<<(Q + 255) / 256, 256>>>(P, L, R, out, Q);
}
