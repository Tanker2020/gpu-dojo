#include <cuda_runtime.h>

#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

// h[t] = a[t] * h[t-1] + b[t] is a scan over AFFINE MAPS f_t(h) = a_t * h + b_t. Composing "f1 then f2" gives another
// affine map: (A2, B2) o (A1, B1) = (A2 * A1, A2 * B1 + B2). That operator is associative, so the recurrence can be scanned
// in parallel exactly like a prefix sum, with pairs (A, B) instead of numbers. The output is h[t] = (prefix map)(0).
//
// Single pass with DECOUPLED LOOK-BACK (same structure as the prefix-sum solution): a, b are read once, h written once
// (12 bytes per element). Every tile publishes its AGGREGATE map (this tile alone), then, once it knows the carry-in, its
// INCLUSIVE map (everything up to and including this tile). Aggregate and inclusive maps live in separate slots so a reader
// that sees flag 1 or 2 can read the matching slot without a race.
struct Aff { float A, B; };
__device__ __forceinline__ Aff then(Aff first, Aff second) { return {second.A * first.A, second.A * first.B + second.B}; }

__device__ __forceinline__ unsigned long long pack(Aff v) { return ((unsigned long long)__float_as_uint(v.B) << 32) | __float_as_uint(v.A); }
__device__ __forceinline__ Aff unpack(unsigned long long u) { return {__uint_as_float((unsigned)u), __uint_as_float((unsigned)(u >> 32))}; }

__global__ void affine_scan(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ h, int N,
                            unsigned long long* agg, unsigned long long* inc, unsigned int* flags, unsigned int* counter) {
    __shared__ unsigned int s_tile;
    __shared__ Aff s_warp[THREADS / 32];
    __shared__ float s_h0;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    const unsigned int tile = s_tile;
    const int first = (int)tile * TILE + t * ITEMS;

    // 1. Load ITEMS consecutive (a, b) per thread; positions past N are the identity map (1, 0).
    float av[ITEMS], bv[ITEMS];
    if (first + ITEMS <= N) {
        const float4* pa = reinterpret_cast<const float4*>(a + first);
        const float4* pb = reinterpret_cast<const float4*>(b + first);
        float4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1];
        av[0] = a0.x; av[1] = a0.y; av[2] = a0.z; av[3] = a0.w; av[4] = a1.x; av[5] = a1.y; av[6] = a1.z; av[7] = a1.w;
        bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w; bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
    } else {
        for (int k = 0; k < ITEMS; ++k) { bool ok = first + k < N; av[k] = ok ? a[first + k] : 1.0f; bv[k] = ok ? b[first + k] : 0.0f; }
    }

    // 2. Scan inside the thread, then across the warp (shuffles) and across the block's warps.
    Aff run = {1.0f, 0.0f}, loc[ITEMS];
    for (int k = 0; k < ITEMS; ++k) { run = then(run, Aff{av[k], bv[k]}); loc[k] = run; }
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
    Aff tile_total = s_warp[THREADS / 32 - 1];
    Aff before_warp = warp ? s_warp[warp - 1] : Aff{1.0f, 0.0f};
    Aff in_warp = {__shfl_up_sync(0xffffffffu, x.A, 1), __shfl_up_sync(0xffffffffu, x.B, 1)};
    if (lane == 0) in_warp = {1.0f, 0.0f};
    Aff excl = then(before_warp, in_warp);                 // everything in this tile before my first element

    // 3. Look back: what is h at the end of the previous tile?
    if (t == 0) {
        float h0 = 0.0f;
        if (tile > 0) {
            *reinterpret_cast<volatile unsigned long long*>(&agg[tile]) = pack(tile_total);
            __threadfence();
            *reinterpret_cast<volatile unsigned int*>(&flags[tile]) = 1u;
            Aff acc = {1.0f, 0.0f};                        // composed maps of tiles j+1 .. tile-1
            int j = (int)tile - 1;
            while (true) {
                unsigned int f = *reinterpret_cast<volatile unsigned int*>(&flags[j]);
                if (f == 0) continue;                      // predecessor has not published yet: wait
                __threadfence();
                if (f == 2) {                              // inclusive map from the very start: apply it to h = 0 and stop
                    Aff p = unpack(*reinterpret_cast<volatile unsigned long long*>(&inc[j]));
                    acc = then(p, acc);
                    break;
                }
                Aff g = unpack(*reinterpret_cast<volatile unsigned long long*>(&agg[j]));
                acc = then(g, acc);
                if (j == 0) break;
                --j;
            }
            h0 = acc.B;                                    // (acc)(0)
        }
        // Publish the inclusive map of this tile (tiles after me can stop at it).
        Aff mine = then(Aff{0.0f, h0}, tile_total);        // "constant h0" followed by my tile
        *reinterpret_cast<volatile unsigned long long*>(&inc[tile]) = pack(mine);
        __threadfence();
        *reinterpret_cast<volatile unsigned int*>(&flags[tile]) = 2u;
        s_h0 = h0;
    }
    __syncthreads();

    // 4. h at the start of my first element, then finish the thread's run.
    float hin = excl.A * s_h0 + excl.B;
    float outv[ITEMS];
    for (int k = 0; k < ITEMS; ++k) outv[k] = loc[k].A * hin + loc[k].B;
    if (first + ITEMS <= N) {
        float4* q = reinterpret_cast<float4*>(h + first);
        q[0] = make_float4(outv[0], outv[1], outv[2], outv[3]);
        q[1] = make_float4(outv[4], outv[5], outv[6], outv[7]);
    } else {
        for (int k = 0; k < ITEMS; ++k) if (first + k < N) h[first + k] = outv[k];
    }
}

void solve(const float* a, const float* b, float* h, int N) {
    static void* scratch = nullptr;
    static size_t cap = 0;
    int tiles = (N + TILE - 1) / TILE;
    size_t need = (size_t)tiles * (2 * sizeof(unsigned long long) + sizeof(unsigned int)) + 2 * sizeof(unsigned int);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need);
        cap = need;
    }
    cudaMemset(scratch, 0, need);                          // flags = 0, counter = 0
    unsigned long long* agg = static_cast<unsigned long long*>(scratch);
    unsigned long long* inc = agg + tiles;
    unsigned int* flags = reinterpret_cast<unsigned int*>(inc + tiles);
    unsigned int* counter = flags + tiles;
    affine_scan<<<tiles, THREADS>>>(a, b, h, N, agg, inc, flags, counter);
}
