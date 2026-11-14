#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>

// Paged KV cache.
//   Pool:  K and V, each [num_pages][page_size][heads][dim] floats, allocated ONCE in kv_create (the fixed budget).
//   Pages: a host free list (a stack, so freed pages are reused first) and, per sequence, the list of its pages + token count.
//   Append: one H2D copy of K, one of V, one of the sequence's page table; a scatter kernel writes token i of the batch into
//           page_table[pos / page_size], slot pos % page_size.
//   Attend: split-K attention. Stage 1: one block per (chunk of 128 tokens, head); a warp handles a token (lanes over the head
//           dimension), keeps an online softmax (m, l, acc); the 4 warps are merged in shared memory. Stage 2: one block per
//           head merges the chunks' (m, l, acc). Only the last chunk is partial, so slots past `len` are never read.
enum { CH = 128, TPB = 128 };

struct SeqInfo { std::vector<int> pages; int len = 0; };

struct KV {
    int P, ps, H, D;
    float *K = nullptr, *V = nullptr;
    std::vector<int> free_list;
    std::unordered_map<int, SeqInfo> seqs;
    float *stk = nullptr, *stv = nullptr; size_t st_cap = 0;     // staging for appended tokens (floats), grown geometrically
    int* pt = nullptr; size_t pt_cap = 0;                        // device copy of one sequence's page table
    float *dq = nullptr, *dout = nullptr, *scratch = nullptr;
    size_t max_chunks = 0;
};

__global__ void k_scatter(const float* sk, const float* sv, const int* pt, float* K, float* V, int old_len, int tokens, int ps, int row) {
    size_t total = (size_t)tokens * row;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        int i = (int)(e / row), r = (int)(e % row);
        int pos = old_len + i;
        size_t dst = ((size_t)pt[pos / ps] * ps + pos % ps) * row + r;
        K[dst] = sk[e];
        V[dst] = sv[e];
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_attn_part(const float* K, const float* V, const int* pt, int len, int ps, int H, int D, const float* q,
                            float* scratch, int max_chunks) {
    __shared__ float sm[4], sl[4], sacc[4][128];
    int head = blockIdx.y, chunk = blockIdx.x;
    int t0 = chunk * CH, t1 = min(len, t0 + CH);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float scale = rsqrtf((float)D);
    float qr[4], acc[4];
    for (int j = 0; j < 4; ++j) { int d = lane + 32 * j; qr[j] = d < D ? q[head * D + d] * scale : 0.f; acc[j] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int t = t0 + warp; t < t1; t += 4) {
        int pg = t / ps, slot = t - pg * ps;
        size_t base = ((size_t)pt[pg] * ps + slot) * H * D + (size_t)head * D;
        float s = 0.f;
        for (int j = 0; j < 4; ++j) { int d = lane + 32 * j; if (d < D) s += qr[j] * K[base + d]; }
        s = warp_sum(s);
        float mn = fmaxf(m, s), sc = expf(m - mn), p = expf(s - mn);
        l = l * sc + p;
        for (int j = 0; j < 4; ++j) { int d = lane + 32 * j; acc[j] = acc[j] * sc + (d < D ? p * V[base + d] : 0.f); }
        m = mn;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    for (int j = 0; j < 4; ++j) { int d = lane + 32 * j; if (d < D) sacc[warp][d] = acc[j]; }
    __syncthreads();
    float mb = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float* dst = scratch + ((size_t)head * max_chunks + chunk) * (D + 2);
    if (threadIdx.x < D) {
        float a = 0.f;
        for (int w = 0; w < 4; ++w) a += sacc[w][threadIdx.x] * expf(sm[w] - mb);
        dst[threadIdx.x] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.f;
        for (int w = 0; w < 4; ++w) L += sl[w] * expf(sm[w] - mb);
        dst[D] = mb; dst[D + 1] = L;
    }
}

__global__ void k_attn_merge(const float* scratch, int chunks, int max_chunks, int D, float* out) {
    int head = blockIdx.x, d = threadIdx.x;
    const float* base = scratch + (size_t)head * max_chunks * (D + 2);
    float M = -INFINITY;
    for (int c = 0; c < chunks; ++c) M = fmaxf(M, base[(size_t)c * (D + 2) + D]);
    float L = 0.f, a = 0.f;
    for (int c = 0; c < chunks; ++c) {
        const float* p = base + (size_t)c * (D + 2);
        float w = expf(p[D] - M);
        L += p[D + 1] * w;
        if (d < D) a += p[d] * w;
    }
    if (d < D) out[head * D + d] = a / L;
}

KV* kv_create(int num_pages, int page_size, int heads, int dim) {
    KV* kv = new KV;
    kv->P = num_pages; kv->ps = page_size; kv->H = heads; kv->D = dim;
    size_t pool = (size_t)num_pages * page_size * heads * dim * sizeof(float);
    cudaMalloc(&kv->K, pool);
    cudaMalloc(&kv->V, pool);
    kv->max_chunks = ((size_t)num_pages * page_size + CH - 1) / CH + 1;
    cudaMalloc(&kv->scratch, (size_t)heads * kv->max_chunks * (dim + 2) * sizeof(float));
    cudaMalloc(&kv->dq, (size_t)heads * dim * sizeof(float));
    cudaMalloc(&kv->dout, (size_t)heads * dim * sizeof(float));
    for (int p = num_pages - 1; p >= 0; --p) kv->free_list.push_back(p);    // page 0 is handed out first
    return kv;
}

static void ensure_staging(KV* kv, size_t floats) {
    if (floats <= kv->st_cap) return;
    size_t nc = std::max<size_t>({floats, kv->st_cap * 2, 4096});
    cudaFree(kv->stk); cudaFree(kv->stv);
    cudaMalloc(&kv->stk, nc * sizeof(float));
    cudaMalloc(&kv->stv, nc * sizeof(float));
    kv->st_cap = nc;
}
static void ensure_pt(KV* kv, size_t n) {
    if (n <= kv->pt_cap) return;
    size_t nc = std::max<size_t>({n, kv->pt_cap * 2, 256});
    cudaFree(kv->pt);
    cudaMalloc(&kv->pt, nc * sizeof(int));
    kv->pt_cap = nc;
}

int kv_append(KV* kv, int seq, const float* h_k, const float* h_v, int tokens) {
    if (tokens <= 0) return 0;
    SeqInfo& s = kv->seqs[seq];
    int have = (int)s.pages.size();
    int need = (s.len + tokens + kv->ps - 1) / kv->ps - have;
    if (need > (int)kv->free_list.size()) {                     // all or nothing
        if (s.len == 0) kv->seqs.erase(seq);
        return 0;
    }
    for (int i = 0; i < need; ++i) { s.pages.push_back(kv->free_list.back()); kv->free_list.pop_back(); }
    size_t row = (size_t)kv->H * kv->D, floats = (size_t)tokens * row;
    ensure_staging(kv, floats);
    ensure_pt(kv, s.pages.size());
    cudaMemcpyAsync(kv->stk, h_k, floats * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(kv->stv, h_v, floats * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(kv->pt, s.pages.data(), s.pages.size() * sizeof(int), cudaMemcpyHostToDevice);
    int blocks = (int)std::min<size_t>((floats + 255) / 256, 1024);
    k_scatter<<<blocks, 256>>>(kv->stk, kv->stv, kv->pt, kv->K, kv->V, s.len, tokens, kv->ps, (int)row);
    s.len += tokens;
    return tokens;
}

void kv_free_seq(KV* kv, int seq) {
    auto it = kv->seqs.find(seq);
    if (it == kv->seqs.end()) return;
    for (int p : it->second.pages) kv->free_list.push_back(p);
    kv->seqs.erase(it);
}

int kv_free_pages(KV* kv) { return (int)kv->free_list.size(); }

void kv_attend(KV* kv, int seq, const float* h_q, float* h_out) {
    int HD = kv->H * kv->D;
    auto it = kv->seqs.find(seq);
    if (it == kv->seqs.end() || it->second.len == 0) { for (int i = 0; i < HD; ++i) h_out[i] = 0.f; return; }
    SeqInfo& s = it->second;
    ensure_pt(kv, s.pages.size());
    cudaMemcpyAsync(kv->dq, h_q, (size_t)HD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(kv->pt, s.pages.data(), s.pages.size() * sizeof(int), cudaMemcpyHostToDevice);
    int chunks = (s.len + CH - 1) / CH;
    k_attn_part<<<dim3(chunks, kv->H), TPB>>>(kv->K, kv->V, kv->pt, s.len, kv->ps, kv->H, kv->D, kv->dq, kv->scratch, (int)kv->max_chunks);
    k_attn_merge<<<kv->H, 128>>>(kv->scratch, chunks, (int)kv->max_chunks, kv->D, kv->dout);
    cudaMemcpy(h_out, kv->dout, (size_t)HD * sizeof(float), cudaMemcpyDeviceToHost);
}

void kv_destroy(KV* kv) {
    cudaFree(kv->K); cudaFree(kv->V); cudaFree(kv->stk); cudaFree(kv->stv); cudaFree(kv->pt);
    cudaFree(kv->dq); cudaFree(kv->dout); cudaFree(kv->scratch);
    delete kv;
}
