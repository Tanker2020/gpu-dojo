#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <algorithm>

// Rollups in a two-level grid, all on the device.
//   Level 0: one Cell per (sensor, bucket): count, sum (double), min and max (as order-preserving 32-bit integers).
//   Level 1: one Cell per (sensor, group of G = 32 consecutive buckets).
// Ingest: one thread per reading updates BOTH levels with atomics (the batch may be in any order, any number of readings may hit
// the same cell). Query: one block per query, one warp per sensor; the bucket range of a sensor is cut into <= 31 fine cells at
// each end and whole coarse cells in the middle, so a sensor costs at most ~70 cell reads however long the time range is.
enum { G = 32 };

struct Cell { double sum; unsigned cnt, mn, mx, pad; };           // 24 bytes
struct QRes { long long cnt; double sum; float mn, mx; };

struct TS {
    int S, B, W, Bg;
    Cell *c0 = nullptr, *c1 = nullptr;
    int *d_sensor = nullptr, *d_time = nullptr; float* d_val = nullptr; size_t ing_cap = 0;
    int* d_q = nullptr; QRes* d_res = nullptr; size_t q_cap = 0;
};

__device__ __forceinline__ unsigned enc(float f) { unsigned u = __float_as_uint(f); return (u >> 31) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float dec(unsigned u) { return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u); }

__global__ void k_init(Cell* c, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { c[i].sum = 0.0; c[i].cnt = 0; c[i].mn = 0xffffffffu; c[i].mx = 0u; c[i].pad = 0; }
}

__device__ __forceinline__ void add(Cell* c, float v, unsigned e) {
    atomicAdd(&c->cnt, 1u);
    atomicAdd(&c->sum, (double)v);
    atomicMin(&c->mn, e);
    atomicMax(&c->mx, e);
}

__global__ void k_ingest(const int* sensor, const int* time, const float* val, int n, int B, int Bg, int W, Cell* c0, Cell* c1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = time[i] / W;
    float v = val[i];
    unsigned e = enc(v);
    add(&c0[(size_t)sensor[i] * B + b], v, e);
    add(&c1[(size_t)sensor[i] * Bg + b / G], v, e);
}

struct Acc { unsigned long long cnt; double sum; unsigned mn, mx; };
__device__ __forceinline__ void merge(Acc& a, const Cell& c) {
    if (c.cnt) { a.cnt += c.cnt; a.sum += c.sum; a.mn = min(a.mn, c.mn); a.mx = max(a.mx, c.mx); }
}

__global__ void k_query(const int* q, QRes* res, int B, int Bg, const Cell* c0, const Cell* c1) {
    __shared__ unsigned long long scnt[8]; __shared__ double ssum[8]; __shared__ unsigned smn[8], smx[8];
    int qi = blockIdx.x;
    int slo = q[4 * qi], shi = q[4 * qi + 1], blo = q[4 * qi + 2], bhi = q[4 * qi + 3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gl = (blo + G - 1) / G, gh = (bhi + 1) / G;             // groups gl .. gh-1 are fully inside [blo, bhi]
    bool coarse = gh > gl;
    int fine_a_end = coarse ? gl * G : bhi + 1;                  // fine cells blo .. fine_a_end-1
    int fine_b_beg = coarse ? gh * G : bhi + 1;                  // fine cells fine_b_beg .. bhi
    int na = fine_a_end - blo, nb = bhi + 1 - fine_b_beg, ng = coarse ? gh - gl : 0;
    Acc a{0, 0.0, 0xffffffffu, 0u};
    for (int s = slo + warp; s <= shi; s += 8) {
        const Cell* row0 = c0 + (size_t)s * B;
        const Cell* row1 = c1 + (size_t)s * Bg;
        for (int j = lane; j < na + nb + ng; j += 32) {
            if (j < na) merge(a, row0[blo + j]);
            else if (j < na + nb) merge(a, row0[fine_b_beg + (j - na)]);
            else merge(a, row1[gl + (j - na - nb)]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long cc = __shfl_down_sync(0xffffffffu, a.cnt, o);
        double ss = __shfl_down_sync(0xffffffffu, a.sum, o);
        unsigned m1 = __shfl_down_sync(0xffffffffu, a.mn, o), m2 = __shfl_down_sync(0xffffffffu, a.mx, o);
        a.cnt += cc; a.sum += ss; a.mn = min(a.mn, m1); a.mx = max(a.mx, m2);
    }
    if (lane == 0) { scnt[warp] = a.cnt; ssum[warp] = a.sum; smn[warp] = a.mn; smx[warp] = a.mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        Acc t{0, 0.0, 0xffffffffu, 0u};
        for (int w = 0; w < 8; ++w) { t.cnt += scnt[w]; t.sum += ssum[w]; t.mn = min(t.mn, smn[w]); t.mx = max(t.mx, smx[w]); }
        QRes r{(long long)t.cnt, t.cnt ? t.sum : 0.0, t.cnt ? dec(t.mn) : 0.f, t.cnt ? dec(t.mx) : 0.f};
        res[qi] = r;
    }
}

TS* ts_create(int num_sensors, int num_buckets, int bucket_width) {
    TS* t = new TS;
    t->S = num_sensors; t->B = num_buckets; t->W = bucket_width; t->Bg = (num_buckets + G - 1) / G;
    size_t n0 = (size_t)num_sensors * num_buckets, n1 = (size_t)num_sensors * t->Bg;
    cudaMalloc(&t->c0, n0 * sizeof(Cell));
    cudaMalloc(&t->c1, n1 * sizeof(Cell));
    k_init<<<(unsigned)((n0 + 255) / 256), 256>>>(t->c0, n0);
    k_init<<<(unsigned)((n1 + 255) / 256), 256>>>(t->c1, n1);
    return t;
}

void ts_ingest(TS* t, const int* h_sensor, const int* h_time, const float* h_value, int n) {
    if (n <= 0) return;
    if ((size_t)n > t->ing_cap) {
        size_t nc = std::max<size_t>({(size_t)n, t->ing_cap * 2, 4096});
        cudaFree(t->d_sensor); cudaFree(t->d_time); cudaFree(t->d_val);
        cudaMalloc(&t->d_sensor, nc * 4); cudaMalloc(&t->d_time, nc * 4); cudaMalloc(&t->d_val, nc * 4);
        t->ing_cap = nc;
    }
    cudaMemcpyAsync(t->d_sensor, h_sensor, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(t->d_time, h_time, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(t->d_val, h_value, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_ingest<<<(n + 255) / 256, 256>>>(t->d_sensor, t->d_time, t->d_val, n, t->B, t->Bg, t->W, t->c0, t->c1);
}

void ts_query(TS* t, int q, const int* h_slo, const int* h_shi, const int* h_blo, const int* h_bhi,
              long long* h_count, double* h_sum, float* h_min, float* h_max) {
    if (q <= 0) return;
    if ((size_t)q > t->q_cap) {
        size_t nc = std::max<size_t>({(size_t)q, t->q_cap * 2, 1024});
        cudaFree(t->d_q); cudaFree(t->d_res);
        cudaMalloc(&t->d_q, nc * 4 * sizeof(int)); cudaMalloc(&t->d_res, nc * sizeof(QRes));
        t->q_cap = nc;
    }
    std::vector<int> packed((size_t)q * 4);                              // one upload instead of four
    for (int i = 0; i < q; ++i) { packed[4 * i] = h_slo[i]; packed[4 * i + 1] = h_shi[i]; packed[4 * i + 2] = h_blo[i]; packed[4 * i + 3] = h_bhi[i]; }
    cudaMemcpyAsync(t->d_q, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice);
    k_query<<<q, 256>>>(t->d_q, t->d_res, t->B, t->Bg, t->c0, t->c1);
    std::vector<QRes> res(q);
    cudaMemcpy(res.data(), t->d_res, (size_t)q * sizeof(QRes), cudaMemcpyDeviceToHost);
    for (int i = 0; i < q; ++i) { h_count[i] = res[i].cnt; h_sum[i] = res[i].sum; h_min[i] = res[i].mn; h_max[i] = res[i].mx; }
}

void ts_destroy(TS* t) {
    cudaFree(t->c0); cudaFree(t->c1); cudaFree(t->d_sensor); cudaFree(t->d_time); cudaFree(t->d_val);
    cudaFree(t->d_q); cudaFree(t->d_res);
    delete t;
}
