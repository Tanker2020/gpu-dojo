#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

// Design 1: keep the pool SORTED. Pushes append and mark the pool dirty; a pop re-sorts the whole pool (a bitonic sort in global
// memory, padded to a power of two) when it is dirty, then takes the first k keys and moves the rest to the front. It is
// correct and uses no host memory for the data, but every push/pop cycle pays for a full sort of everything in the queue.
enum { MAXK = 4096 };

struct PQ {
    unsigned long long* a = nullptr;    // sorted (descending) when !dirty, first N entries valid; padded with 0 up to a power of two when sorting
    unsigned long long* b = nullptr;
    size_t cap = 0, N = 0;
    bool dirty = false;
    int* out_ids = nullptr;
    float* out_scores = nullptr;
};

__device__ __forceinline__ unsigned long long make_key(float s, int id) {
    unsigned u = __float_as_uint(s);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)(~(unsigned)id);
}

__global__ void k_make_keys(const float* scores, const int* ids, unsigned long long* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_key(scores[i], ids[i]);
}
__global__ void k_pad(unsigned long long* a, size_t from, size_t to) {
    size_t i = from + blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < to) a[i] = 0;
}
__global__ void k_bitonic(unsigned long long* a, size_t n, size_t j, size_t k) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t ixj = i ^ j;
    if (ixj > i) {
        bool desc = (i & k) == 0;
        unsigned long long x = a[i], y = a[ixj];
        if (desc ? x < y : x > y) { a[i] = y; a[ixj] = x; }
    }
}
__global__ void k_decode(const unsigned long long* a, int kk, int* ids, float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kk) {
        unsigned long long k = a[i];
        unsigned u = (unsigned)(k >> 32);
        u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        scores[i] = __uint_as_float(u);
        ids[i] = (int)(~(unsigned)k);
    }
}
__global__ void k_move(const unsigned long long* src, unsigned long long* dst, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

static size_t pow2(size_t x) { size_t p = 1; while (p < x) p <<= 1; return p; }

PQ* pq_create() {
    PQ* q = new PQ;
    cudaMalloc(&q->out_ids, MAXK * sizeof(int));
    cudaMalloc(&q->out_scores, MAXK * sizeof(float));
    return q;
}

static void ensure(PQ* q, size_t need) {
    size_t nc = std::max<size_t>(pow2(need), 1024);
    if (nc <= q->cap) return;
    unsigned long long *a, *b;
    cudaMalloc(&a, nc * sizeof(unsigned long long));
    cudaMalloc(&b, nc * sizeof(unsigned long long));
    if (q->N) cudaMemcpy(a, q->a, q->N * sizeof(unsigned long long), cudaMemcpyDeviceToDevice);
    cudaFree(q->a); cudaFree(q->b);
    q->a = a; q->b = b; q->cap = nc;
}

void pq_push(PQ* q, const float* h_scores, const int* h_ids, int n) {
    if (n <= 0) return;
    ensure(q, q->N + n);
    float* ds = (float*)q->b;            // b is idle between pops: staging
    int* di = (int*)q->b + n;
    cudaMemcpy(ds, h_scores, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(di, h_ids, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_make_keys<<<(n + 255) / 256, 256>>>(ds, di, q->a + q->N, n);
    q->N += n;
    q->dirty = true;
}

int pq_pop_top(PQ* q, int k, int* h_out_ids, float* h_out_scores) {
    int kk = (int)std::min<size_t>(std::min<size_t>((size_t)std::max(k, 0), (size_t)MAXK), q->N);
    if (kk == 0) return 0;
    if (q->dirty) {
        size_t P = pow2(q->N);
        if (P > q->N) k_pad<<<(unsigned)((P - q->N + 255) / 256), 256>>>(q->a, q->N, P);
        for (size_t kk2 = 2; kk2 <= P; kk2 <<= 1)
            for (size_t j = kk2 >> 1; j > 0; j >>= 1) k_bitonic<<<(unsigned)((P + 255) / 256), 256>>>(q->a, P, j, kk2);
        q->dirty = false;
    }
    k_decode<<<(kk + 255) / 256, 256>>>(q->a, kk, q->out_ids, q->out_scores);
    cudaMemcpy(h_out_ids, q->out_ids, (size_t)kk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_scores, q->out_scores, (size_t)kk * 4, cudaMemcpyDeviceToHost);
    size_t rest = q->N - kk;
    if (rest) k_move<<<(unsigned)((rest + 255) / 256), 256>>>(q->a + kk, q->b, rest);   // the rest is still sorted
    std::swap(q->a, q->b);
    q->N = rest;
    return kk;
}

int pq_size(PQ* q) { return (int)q->N; }

void pq_destroy(PQ* q) {
    cudaFree(q->a); cudaFree(q->b); cudaFree(q->out_ids); cudaFree(q->out_scores);
    delete q;
}
