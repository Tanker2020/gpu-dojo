#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <utility>

// Sparse matrix builder. Adds are APPENDED (key = row * cols + col, value) to a device buffer: O(batch), no sorting. smb_finalize does
// the real work, once for all the batches since the previous finalize:
//   1. LSD radix sort of (key, value) pairs, 8 bits per pass, only as many passes as the keys have bits;
//   2. flag the first entry of every run of equal keys, exclusive scan of the flags -> the index of the output entry;
//   3. one thread per output entry sums its run (in double) -> unique sorted keys + summed values (= the canonical COO of the matrix);
//   4. row_ptr by a binary search of r * cols in the sorted keys. The matrix is stored as (sorted keys, values, row_ptr): the column of
//      entry e of row r is keys[e] - r * cols, so no separate column array is needed.
// Buffers A and B ping-pong through the sort; all temporaries live in one block T; everything grows geometrically.
typedef unsigned long long u64;
typedef unsigned u32;

struct SMB {
    int rows, cols, kbits;
    size_t cap = 0, N = 0, nbase = 0;      // N = entries in A (the first nbase are the canonical matrix, the rest are pending adds)
    char *A = nullptr, *B = nullptr, *T = nullptr;
    int* row_ptr = nullptr; float *dx = nullptr, *dy = nullptr;
    bool dirty = false, built = false;
};

static u64* KEYS(char* b, size_t) { return (u64*)b; }
static float* VALS(char* b, size_t cap) { return (float*)(b + 8 * cap); }

// layout of T: flags | pos | starts | hist (256 * (cap / 1024 + 1)) | sums (8192) | counter (4)
struct TLay { u32 *flags, *pos, *starts, *hist, *sums, *counter; };
static TLay tlay(const SMB* s) {
    TLay t; u32* p = (u32*)s->T;
    t.flags = p; t.pos = p + s->cap; t.starts = p + 2 * s->cap; t.hist = p + 3 * s->cap;
    t.sums = t.hist + 256 * (s->cap / 1024 + 1); t.counter = t.sums + 8192;
    return t;
}

// ---------------------------------------------------------------------------------------------------------------- scan
__device__ __forceinline__ u32 block_scan_excl(u32 tot, u32* wsum, u32& block_total) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    u32 inc = tot;
    for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
    if (lane == 31) wsum[w] = inc;
    __syncthreads();
    if (w == 0) {
        u32 v = wsum[lane], i2 = v;
        for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, i2, o); if (lane >= o) i2 += y; }
        wsum[lane] = i2 - v;                       // exclusive per-warp offsets
        if (lane == 31) wsum[32] = i2;
    }
    __syncthreads();
    block_total = wsum[32];
    return wsum[w] + inc - tot;
}

__global__ void k_scan_local(u32* data, size_t n, u32* sums) {
    __shared__ u32 wsum[33];
    size_t base = (size_t)blockIdx.x * 4096 + (size_t)threadIdx.x * 4;
    u32 v[4];
    for (int i = 0; i < 4; ++i) v[i] = base + i < n ? data[base + i] : 0;
    u32 tot = v[0] + v[1] + v[2] + v[3], bt;
    u32 off = block_scan_excl(tot, wsum, bt);
    u32 run = off;
    for (int i = 0; i < 4; ++i) { if (base + i < n) data[base + i] = run; run += v[i]; }
    if (threadIdx.x == 0) sums[blockIdx.x] = bt;
}
__global__ void k_scan_sums(u32* sums, int m) {                   // m <= 4096, one block
    __shared__ u32 wsum[33];
    int base = threadIdx.x * 4;
    u32 v[4];
    for (int i = 0; i < 4; ++i) v[i] = base + i < m ? sums[base + i] : 0;
    u32 tot = v[0] + v[1] + v[2] + v[3], bt;
    u32 off = block_scan_excl(tot, wsum, bt);
    u32 run = off;
    for (int i = 0; i < 4; ++i) { if (base + i < m) sums[base + i] = run; run += v[i]; }
}
__global__ void k_scan_add(u32* data, size_t n, const u32* sums) {
    size_t base = (size_t)blockIdx.x * 4096;
    u32 add = sums[blockIdx.x];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) if (base + i < n) data[base + i] += add;
}
static void scan_excl(u32* data, size_t n, u32* sums) {            // in place; n <= 4096 * 4096
    int nblk = (int)((n + 4095) / 4096);
    k_scan_local<<<nblk, 1024>>>(data, n, sums);
    if (nblk > 1) { k_scan_sums<<<1, 1024>>>(sums, nblk); k_scan_add<<<nblk, 1024>>>(data, n, sums); }
}

// ---------------------------------------------------------------------------------------------------------------- radix sort
__global__ void k_rhist(const u64* keys, size_t n, int shift, u32* H, int nb) {
    __shared__ u32 h[256];
    if (threadIdx.x < 256) h[threadIdx.x] = 0;
    __syncthreads();
    size_t i = (size_t)blockIdx.x * 1024 + threadIdx.x;
    if (i < n) atomicAdd(&h[(keys[i] >> shift) & 255], 1u);
    __syncthreads();
    if (threadIdx.x < 256) H[(size_t)threadIdx.x * nb + blockIdx.x] = h[threadIdx.x];       // digit-major: a plain scan gives global offsets
}
__global__ void k_rscatter(const u64* ks, const float* vs, u64* kd, float* vd, size_t n, int shift, const u32* H, int nb) {
    __shared__ u32 cnt[32][256];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < 32 * 256; i += 1024) (&cnt[0][0])[i] = 0;
    __syncthreads();
    size_t i = (size_t)blockIdx.x * 1024 + threadIdx.x;
    bool valid = i < n;
    u64 key = valid ? ks[i] : 0ull;
    float val = valid ? vs[i] : 0.f;
    u32 d = valid ? (u32)((key >> shift) & 255) : 0xffffffffu;
    u32 m = __match_any_sync(0xffffffffu, d);                          // lanes of this warp with the same digit
    u32 rank = __popc(m & ((1u << lane) - 1));
    if (valid && rank == 0) cnt[w][d] = __popc(m);
    __syncthreads();
    if (threadIdx.x < 256) {                                           // per digit: exclusive prefix over the warps (in order = stable)
        u32 run = 0;
        for (int x = 0; x < 32; ++x) { u32 c = cnt[x][threadIdx.x]; cnt[x][threadIdx.x] = run; run += c; }
    }
    __syncthreads();
    if (valid) {
        size_t pos = H[(size_t)d * nb + blockIdx.x] + cnt[w][d] + rank;
        kd[pos] = key; vd[pos] = val;
    }
}
static void radix_pass(SMB* s, const TLay& t, char* src, char* dst, int shift) {
    int nb = (int)((s->N + 1023) / 1024);
    k_rhist<<<nb, 1024>>>(KEYS(src, s->cap), s->N, shift, t.hist, nb);
    scan_excl(t.hist, (size_t)256 * nb, t.sums);
    k_rscatter<<<nb, 1024>>>(KEYS(src, s->cap), VALS(src, s->cap), KEYS(dst, s->cap), VALS(dst, s->cap), s->N, shift, t.hist, nb);
}

// ---------------------------------------------------------------------------------------------------------------- reduce
__global__ void k_flags(const u64* k, size_t n, u32* flags, u32* pos) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { u32 f = (i == 0 || k[i] != k[i - 1]) ? 1u : 0u; flags[i] = f; pos[i] = f; }
}
__global__ void k_total(const u32* pos, const u32* flags, size_t n, u32* counter) { counter[0] = pos[n - 1] + flags[n - 1]; }
__global__ void k_starts(const u32* flags, const u32* pos, size_t n, u32* starts) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n && flags[i]) starts[pos[i]] = (u32)i;
}
__global__ void k_reduce(const u64* k, const float* v, const u32* starts, u32 nuniq, size_t n, u64* ok, float* ov) {
    u32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= nuniq) return;
    size_t b = starts[u], e = u + 1 < nuniq ? starts[u + 1] : n;
    double acc = 0.0;
    for (size_t i = b; i < e; ++i) acc += (double)v[i];
    ok[u] = k[b]; ov[u] = (float)acc;
}
__global__ void k_rowptr(const u64* keys, size_t nnz, int cols, int rows, int* rp) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r > rows) return;
    u64 target = (u64)r * (u64)cols;
    size_t lo = 0, hi = nnz;
    while (lo < hi) { size_t mid = (lo + hi) / 2; if (keys[mid] < target) lo = mid + 1; else hi = mid; }
    rp[r] = (int)lo;
}
__global__ void k_pack(const int* r, const int* c, const float* v, int n, int cols, u64* k, float* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { k[i] = (u64)r[i] * (u64)cols + (u64)c[i]; o[i] = v[i]; }
}
__global__ void k_spmv(const u64* keys, const float* vals, const int* rp, const float* x, float* y, int rows, int cols) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= rows) return;
    u64 rbase = (u64)r * (u64)cols;
    float acc = 0.f;
    for (int e = rp[r] + lane; e < rp[r + 1]; e += 32) acc += vals[e] * x[(int)(keys[e] - rbase)];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}
__global__ void k_cols(const u64* keys, size_t nnz, int cols, int* out) {
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e < nnz) out[e] = (int)(keys[e] % (u64)cols);
}

// ---------------------------------------------------------------------------------------------------------------- host side
SMB* smb_create(int rows, int cols) {
    SMB* s = new SMB;
    s->rows = rows; s->cols = cols;
    u64 total = (u64)rows * (u64)cols;
    s->kbits = 1; while (s->kbits < 63 && (1ull << s->kbits) < total) ++s->kbits;
    cudaMalloc(&s->row_ptr, (size_t)(rows + 1) * 4);
    cudaMalloc(&s->dx, (size_t)cols * 4);
    cudaMalloc(&s->dy, (size_t)rows * 4);
    return s;
}

static void ensure_cap(SMB* s, size_t need) {
    if (need <= s->cap) return;
    size_t nc = std::max<size_t>({need, s->cap * 2, 4096});
    nc = (nc + 4095) / 4096 * 4096;
    char *A, *B, *T;
    cudaMalloc(&A, nc * 12);
    cudaMalloc(&B, nc * 12);
    cudaMalloc(&T, nc * 13 + 4096 + (size_t)(8192 + 4) * 4 + 4096);
    if (s->N) {
        cudaMemcpyAsync(A, s->A, s->N * 8, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(A + 8 * nc, s->A + 8 * s->cap, s->N * 4, cudaMemcpyDeviceToDevice);
    }
    cudaFree(s->A); cudaFree(s->B); cudaFree(s->T);
    s->A = A; s->B = B; s->T = T; s->cap = nc;
}

void smb_add(SMB* s, const int* h_rows, const int* h_cols, const float* h_vals, int n) {
    if (n <= 0) return;
    ensure_cap(s, s->N + n);
    int* sr = (int*)s->B; int* sc = sr + n; float* sv = VALS(s->B, s->cap);          // B is idle between finalizes: staging
    cudaMemcpyAsync(sr, h_rows, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(sc, h_cols, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(sv, h_vals, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_pack<<<(n + 255) / 256, 256>>>(sr, sc, sv, n, s->cols, KEYS(s->A, s->cap) + s->N, VALS(s->A, s->cap) + s->N);
    s->N += n;
    s->dirty = true;
}

void smb_finalize(SMB* s) {
    if (!s->dirty && s->built) return;
    if (s->dirty && s->N > 0) {
        TLay t = tlay(s);
        char *src = s->A, *dst = s->B;
        for (int shift = 0; shift < s->kbits; shift += 8) { radix_pass(s, t, src, dst, shift); std::swap(src, dst); }
        int blocks = (int)((s->N + 255) / 256);
        k_flags<<<blocks, 256>>>(KEYS(src, s->cap), s->N, t.flags, t.pos);
        scan_excl(t.pos, s->N, t.sums);
        k_total<<<1, 1>>>(t.pos, t.flags, s->N, t.counter);
        k_starts<<<blocks, 256>>>(t.flags, t.pos, s->N, t.starts);
        u32 nuniq = 0;
        cudaMemcpy(&nuniq, t.counter, 4, cudaMemcpyDeviceToHost);
        k_reduce<<<(nuniq + 255) / 256, 256>>>(KEYS(src, s->cap), VALS(src, s->cap), t.starts, nuniq, s->N, KEYS(dst, s->cap), VALS(dst, s->cap));
        s->A = dst; s->B = src;                     // the canonical matrix now lives in `dst`
        s->N = s->nbase = nuniq;
    }
    s->dirty = false;
    k_rowptr<<<(s->rows + 1 + 255) / 256, 256>>>(s->cap ? KEYS(s->A, s->cap) : nullptr, s->nbase, s->cols, s->rows, s->row_ptr);
    s->built = true;
}

int smb_nnz(SMB* s) { return (int)s->nbase; }

void smb_spmv(SMB* s, const float* h_x, float* h_y) {
    cudaMemcpyAsync(s->dx, h_x, (size_t)s->cols * 4, cudaMemcpyHostToDevice);
    k_spmv<<<(unsigned)(((size_t)s->rows * 32 + 255) / 256), 256>>>(s->cap ? KEYS(s->A, s->cap) : nullptr, s->cap ? VALS(s->A, s->cap) : nullptr,
                                                                    s->row_ptr, s->dx, s->dy, s->rows, s->cols);
    cudaMemcpy(h_y, s->dy, (size_t)s->rows * 4, cudaMemcpyDeviceToHost);
}

void smb_get_csr(SMB* s, int* h_row_ptr, int* h_col_idx, float* h_vals) {
    cudaMemcpyAsync(h_row_ptr, s->row_ptr, (size_t)(s->rows + 1) * 4, cudaMemcpyDeviceToHost);
    if (s->nbase) {
        int* dcol = (int*)s->B;
        k_cols<<<(unsigned)((s->nbase + 255) / 256), 256>>>(KEYS(s->A, s->cap), s->nbase, s->cols, dcol);
        cudaMemcpyAsync(h_col_idx, dcol, s->nbase * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_vals, VALS(s->A, s->cap), s->nbase * 4, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();
}

void smb_destroy(SMB* s) {
    cudaFree(s->A); cudaFree(s->B); cudaFree(s->T); cudaFree(s->row_ptr); cudaFree(s->dx); cudaFree(s->dy);
    delete s;
}
