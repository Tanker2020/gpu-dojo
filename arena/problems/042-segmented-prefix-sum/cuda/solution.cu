#include <cuda_runtime.h>
#include <cstdint>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// Segmented inclusive scan in ONE pass with decoupled look-back (see the plain prefix-sum problem).
// An element of the scan is a pair (f, s): f = "a segment head occurs in this range", s = the sum from the
// last head in the range to its end (or the sum of the whole range when there is no head).
// Combining a left range l and a right range r:  (l.f | r.f,  r.f ? r.s : l.s + r.s).   Identity: (0, 0).
struct Pair { float s; int f; };
__device__ __forceinline__ Pair comb(Pair l, Pair r) {
    Pair o;
    o.f = l.f | r.f;
    o.s = r.f ? r.s : l.s + r.s;
    return o;
}
__device__ __forceinline__ Pair shfl_up_pair(Pair x, int o) {
    Pair y;
    y.s = __shfl_up_sync(0xffffffffu, x.s, o);
    y.f = __shfl_up_sync(0xffffffffu, x.f, o);
    return y;
}
// Status word of a tile: high 32 bits = state (0 empty, 1 AGGREGATE of a tile WITHOUT a head, 2 PREFIX:
// the inclusive segmented value at the end of the tile), low 32 bits = the float value.
__device__ __forceinline__ unsigned long long pack(unsigned state, float v) {
    return ((unsigned long long)state << 32) | __float_as_uint(v);
}

__global__ void seg_scan(const float* values, const uint8_t* flags, float* output,
                         unsigned long long* status, unsigned int* counter, int N) {
    __shared__ unsigned int s_tile;
    __shared__ Pair s_warp[THREADS / 32];
    __shared__ float s_excl;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    unsigned int tile = s_tile;
    int base = (int)tile * TILE, first = base + t * ITEMS;
    bool full = base + TILE <= N;

    // 1. Load ITEMS values and flags per thread.
    float v[ITEMS];
    unsigned char fl[ITEMS];
    if (full) {
        const float4* p = reinterpret_cast<const float4*>(values + first);
        float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        uint2 w = *reinterpret_cast<const uint2*>(flags + first);
        for (int k = 0; k < 4; ++k) { fl[k] = (w.x >> (8 * k)) & 0xff; fl[4 + k] = (w.y >> (8 * k)) & 0xff; }
    } else {
        for (int k = 0; k < ITEMS; ++k) {
            bool ok = first + k < N;
            v[k] = ok ? values[first + k] : 0.0f;
            fl[k] = ok ? flags[first + k] : 0;
        }
    }

    // 2. Segmented scan inside the thread's run. lead = number of leading elements with no head yet.
    Pair mine = {0.0f, 0};
    int lead = ITEMS;
    float run = 0.0f;
    for (int k = 0; k < ITEMS; ++k) {
        bool head = fl[k] != 0 || (first + k == 0);
        if (head) { run = v[k]; if (lead == ITEMS) lead = k; mine.f = 1; }
        else run += v[k];
        v[k] = run;
    }
    mine.s = run;

    // 3. Segmented scan of the thread pairs across the warp, then across the warps.
    Pair x = mine;
    for (int o = 1; o < 32; o <<= 1) {
        Pair y = shfl_up_pair(x, o);
        if (lane >= o) x = comb(y, x);
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        Pair w = lane < THREADS / 32 ? s_warp[lane] : Pair{0.0f, 0};
        for (int o = 1; o < 32; o <<= 1) {
            Pair y = shfl_up_pair(w, o);
            if (lane >= o) w = comb(y, w);
        }
        if (lane < THREADS / 32) s_warp[lane] = w;
    }
    __syncthreads();
    Pair tile_agg = s_warp[THREADS / 32 - 1];                  // the whole tile
    Pair ex = shfl_up_pair(x, 1);                              // exclusive within the warp
    if (lane == 0) ex = Pair{0.0f, 0};
    if (warp > 0) ex = comb(s_warp[warp - 1], ex);             // everything before this thread inside the tile

    // 4. Carry into the tile from earlier tiles.
    if (t == 0) {
        float excl = 0.0f;
        if (tile_agg.f) {
            atomicExch(&status[tile], pack(2u, tile_agg.s));   // a head inside: my final value does not depend on anyone
        } else if (tile == 0) {
            atomicExch(&status[tile], pack(2u, tile_agg.s));
        } else {
            atomicExch(&status[tile], pack(1u, tile_agg.s));
        }
        if (tile > 0) {
            int j = (int)tile - 1;
            while (true) {
                unsigned long long s = *reinterpret_cast<volatile unsigned long long*>(&status[j]);
                unsigned state = (unsigned)(s >> 32);
                if (state == 0) continue;
                excl += __uint_as_float((unsigned)s);
                if (state == 2) break;
                --j;
            }
            if (!tile_agg.f) atomicExch(&status[tile], pack(2u, excl + tile_agg.s));
        }
        s_excl = excl;
    }
    __syncthreads();

    // 5. Elements before the first head of this thread get the carry; if a head exists earlier in the tile the
    //    carry is just ex.s, otherwise it also includes the sum coming from earlier tiles.
    float carry = ex.f ? ex.s : s_excl + ex.s;
    for (int k = 0; k < ITEMS; ++k) if (k < lead) v[k] += carry;
    if (full) {
        float4* q = reinterpret_cast<float4*>(output + first);
        q[0] = make_float4(v[0], v[1], v[2], v[3]);
        q[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        for (int k = 0; k < ITEMS; ++k) if (first + k < N) output[first + k] = v[k];
    }
}

void solve(const float* values, const uint8_t* flags, float* output, int N) {
    static unsigned long long* scratch = nullptr;   // [tiles] status words, then the ticket counter
    static size_t cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    size_t need = (size_t)(tiles + 1) * sizeof(unsigned long long);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    cudaMemset(scratch, 0, need);
    seg_scan<<<tiles, THREADS>>>(values, flags, output, scratch, reinterpret_cast<unsigned int*>(scratch + tiles), N);
}
