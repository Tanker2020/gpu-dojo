#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

// Unsorted device pool of 64-bit keys + radix-SELECT on every pop.
//   key = (monotone image of the float score) << 32 | ~id      -> a bigger key is a better item (higher score, then lower id),
//   all keys are distinct because ids are unique, so "the k best items" = "the k biggest keys".
// push: append (O(batch)).  pop(k): find the k-th biggest key with an 8-pass radix select on the device, split the pool into
// "selected" (<= 4096 keys, sorted in one block) and "rest" (the new pool). Nothing but the result crosses PCIe.
enum { MAXK = 4096, SORT_THREADS = 1024 };

struct Sel { unsigned long long prefix; unsigned krem; unsigned ticket; unsigned cnt_sel; unsigned cnt_rest; };

struct PQ {
    unsigned long long* pool = nullptr;     // N live keys, unordered
    unsigned long long* spare = nullptr;    // same capacity: staging for pushes, the "rest" of a pop
    size_t cap = 0, N = 0;
    unsigned* hist = nullptr;               // 256 bins
    Sel* sel = nullptr;
    unsigned long long* out_keys = nullptr; // MAXK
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

__global__ void k_sel_init(Sel* sel, unsigned* hist, unsigned kk) {
    int t = threadIdx.x;
    if (t == 0) { sel->prefix = 0; sel->krem = kk; sel->ticket = 0; sel->cnt_sel = 0; sel->cnt_rest = 0; }
    hist[t] = 0;
}

// One radix pass: histogram of the digit at `shift` among the keys that match the prefix found so far; the LAST block to finish
// picks the digit (no extra launch, no host round trip).
__global__ void k_select_pass(const unsigned long long* keys, size_t n, int shift, Sel* sel, unsigned* hist) {
    __shared__ unsigned sh[256];
    __shared__ bool last;
    for (int b = threadIdx.x; b < 256; b += blockDim.x) sh[b] = 0;
    __syncthreads();
    unsigned long long prefix = sel->prefix;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned long long k = keys[i];
        if (shift == 56 || (k >> (shift + 8)) == prefix) atomicAdd(&sh[(k >> shift) & 255], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x) if (sh[b]) atomicAdd(&hist[b], sh[b]);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = (atomicAdd(&sel->ticket, 1u) == gridDim.x - 1);
    __syncthreads();
    if (last && threadIdx.x == 0) {
        unsigned krem = sel->krem, cum = 0;
        int d = 255;
        for (; d > 0; --d) { unsigned h = __ldcg(&hist[d]); if (cum + h >= krem) break; cum += h; }
        sel->krem = krem - cum;
        sel->prefix = (prefix << 8) | (unsigned)d;
        sel->ticket = 0;
        for (int b = 0; b < 256; ++b) hist[b] = 0;
    }
}

// keys >= threshold -> out_keys, the others -> rest (warp-aggregated appends).
__global__ void k_split(const unsigned long long* keys, size_t n, Sel* sel, unsigned long long* out_keys, unsigned long long* rest) {
    unsigned long long T = sel->prefix;
    int lane = threadIdx.x & 31;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t nn = (n + 31) & ~(size_t)31;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nn; i += stride) {
        bool valid = i < n;
        unsigned long long k = valid ? keys[i] : 0;
        bool take = valid && k >= T, keep = valid && k < T;
        unsigned mt = __ballot_sync(0xffffffffu, take), mk = __ballot_sync(0xffffffffu, keep);
        unsigned bt = 0, bk = 0;
        if (lane == 0) { if (mt) bt = atomicAdd(&sel->cnt_sel, __popc(mt)); if (mk) bk = atomicAdd(&sel->cnt_rest, __popc(mk)); }
        bt = __shfl_sync(0xffffffffu, bt, 0); bk = __shfl_sync(0xffffffffu, bk, 0);
        unsigned below = (1u << lane) - 1;
        if (take) { unsigned p = bt + __popc(mt & below); if (p < MAXK) out_keys[p] = k; }
        if (keep) rest[bk + __popc(mk & below)] = k;
    }
}

// Bitonic sort (descending) of the selected keys in shared memory, then decode ids and scores.
__global__ void k_sort_out(const unsigned long long* out_keys, Sel* sel, int* ids, float* scores, int P) {
    __shared__ unsigned long long s[MAXK];
    int cnt = (int)min(sel->cnt_sel, (unsigned)MAXK);
    for (int i = threadIdx.x; i < P; i += blockDim.x) s[i] = i < cnt ? out_keys[i] : 0ull;
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = (i & k) == 0;
                    unsigned long long a = s[i], b = s[ixj];
                    if (desc ? a < b : a > b) { s[i] = b; s[ixj] = a; }
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        unsigned long long k = s[i];
        unsigned u = (unsigned)(k >> 32);
        u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        scores[i] = __uint_as_float(u);
        ids[i] = (int)(~(unsigned)k);
    }
}

PQ* pq_create() {
    PQ* q = new PQ;
    cudaMalloc(&q->hist, 256 * sizeof(unsigned));
    cudaMalloc(&q->sel, sizeof(Sel));
    cudaMalloc(&q->out_keys, MAXK * sizeof(unsigned long long));
    cudaMalloc(&q->out_ids, MAXK * sizeof(int));
    cudaMalloc(&q->out_scores, MAXK * sizeof(float));
    return q;
}

static void ensure(PQ* q, size_t need) {
    if (need <= q->cap) return;
    size_t nc = std::max<size_t>({need, q->cap * 2, 1024});
    unsigned long long *p, *s;
    cudaMalloc(&p, nc * sizeof(unsigned long long));
    cudaMalloc(&s, nc * sizeof(unsigned long long));
    if (q->N) cudaMemcpyAsync(p, q->pool, q->N * sizeof(unsigned long long), cudaMemcpyDeviceToDevice);
    cudaFree(q->pool); cudaFree(q->spare);
    q->pool = p; q->spare = s; q->cap = nc;
}

void pq_push(PQ* q, const float* h_scores, const int* h_ids, int n) {
    if (n <= 0) return;
    ensure(q, q->N + n);
    // the spare buffer doubles as staging for the raw (score, id) pairs: it is idle between pops
    float* ds = (float*)q->spare;
    int* di = (int*)q->spare + n;
    cudaMemcpyAsync(ds, h_scores, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(di, h_ids, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_make_keys<<<(n + 255) / 256, 256>>>(ds, di, q->pool + q->N, n);
    q->N += n;
}

int pq_pop_top(PQ* q, int k, int* h_out_ids, float* h_out_scores) {
    int kk = (int)std::min<size_t>(std::min<size_t>((size_t)std::max(k, 0), (size_t)MAXK), q->N);
    if (kk == 0) return 0;
    k_sel_init<<<1, 256>>>(q->sel, q->hist, (unsigned)kk);
    int blocks = (int)std::min<size_t>((q->N + 1023) / 1024, 528);
    for (int shift = 56; shift >= 0; shift -= 8) k_select_pass<<<blocks, 256>>>(q->pool, q->N, shift, q->sel, q->hist);
    k_split<<<blocks, 256>>>(q->pool, q->N, q->sel, q->out_keys, q->spare);
    int P = 2; while (P < kk) P <<= 1;                        // sort only as many slots as needed (a power of two)
    k_sort_out<<<1, SORT_THREADS>>>(q->out_keys, q->sel, q->out_ids, q->out_scores, P);
    cudaMemcpy(h_out_ids, q->out_ids, (size_t)kk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_scores, q->out_scores, (size_t)kk * 4, cudaMemcpyDeviceToHost);
    std::swap(q->pool, q->spare);
    q->N -= kk;
    return kk;
}

int pq_size(PQ* q) { return (int)q->N; }

void pq_destroy(PQ* q) {
    cudaFree(q->pool); cudaFree(q->spare); cudaFree(q->hist); cudaFree(q->sel);
    cudaFree(q->out_keys); cudaFree(q->out_ids); cudaFree(q->out_scores);
    delete q;
}
