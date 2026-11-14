#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>

// Design 1: the same page allocator, the same append path and the same budget as Design 2, but the textbook attention kernel
// (one block per head, scores through global memory, a serial weighted sum).


struct SeqInfo { std::vector<int> pages; int len = 0; };

struct KV {
    int P, ps, H, D;
    float *K = nullptr, *V = nullptr;
    std::vector<int> free_list;
    std::unordered_map<int, SeqInfo> seqs;
    float *stk = nullptr, *stv = nullptr; size_t st_cap = 0;     // staging for appended tokens (floats), grown geometrically
    int* pt = nullptr; size_t pt_cap = 0;                        // device copy of one sequence's page table
    float *dq = nullptr, *dout = nullptr, *scratch = nullptr;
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

// One block per head. Thread-per-token scores into global memory, then max, then weights + sum, then thread-per-output-dimension
// weighted sum over ALL tokens. Only `heads` blocks run, so most of the GPU idles, and the final loop is serial over the tokens.
__global__ void k_attn_naive(const float* K, const float* V, const int* pt, int len, int ps, int H, int D, const float* q, float* scores,
                             size_t maxlen, float* out) {
    __shared__ float red[256];
    int head = blockIdx.x, tid = threadIdx.x;
    float* sc = scores + (size_t)head * maxlen;
    float scale = rsqrtf((float)D), m = -INFINITY;
    for (int t = tid; t < len; t += 256) {
        int pg = t / ps, slot = t - pg * ps;
        const float* k = K + ((size_t)pt[pg] * ps + slot) * H * D + (size_t)head * D;
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += q[head * D + d] * k[d];
        s *= scale;
        sc[t] = s;
        m = fmaxf(m, s);
    }
    red[tid] = m; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]); __syncthreads(); }
    float M = red[0]; __syncthreads();
    float sum = 0.f;
    for (int t = tid; t < len; t += 256) { float w = expf(sc[t] - M); sc[t] = w; sum += w; }
    red[tid] = sum; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) red[tid] += red[tid + o]; __syncthreads(); }
    float L = red[0];
    if (tid < D) {
        float a = 0.f;
        for (int t = 0; t < len; ++t) {
            int pg = t / ps, slot = t - pg * ps;
            a += sc[t] * V[((size_t)pt[pg] * ps + slot) * H * D + (size_t)head * D + tid];
        }
        out[head * D + tid] = a / L;
    }
}

KV* kv_create(int num_pages, int page_size, int heads, int dim) {
    KV* kv = new KV;
    kv->P = num_pages; kv->ps = page_size; kv->H = heads; kv->D = dim;
    size_t pool = (size_t)num_pages * page_size * heads * dim * sizeof(float);
    cudaMalloc(&kv->K, pool);
    cudaMalloc(&kv->V, pool);
    cudaMalloc(&kv->scratch, (size_t)heads * num_pages * page_size * sizeof(float));      // one score per token and head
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
    k_attn_naive<<<kv->H, 256>>>(kv->K, kv->V, kv->pt, s.len, kv->ps, kv->H, kv->D, kv->dq, kv->scratch, (size_t)kv->P * kv->ps, kv->dout);
    cudaMemcpy(h_out, kv->dout, (size_t)HD * sizeof(float), cudaMemcpyDeviceToHost);
}

void kv_destroy(KV* kv) {
    cudaFree(kv->K); cudaFree(kv->V); cudaFree(kv->stk); cudaFree(kv->stv); cudaFree(kv->pt);
    cudaFree(kv->dq); cudaFree(kv->dout); cudaFree(kv->scratch);
    delete kv;
}
