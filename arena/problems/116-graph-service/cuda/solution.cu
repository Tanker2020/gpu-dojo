#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <utility>

// Graph service: the CSR graph stays on the device. Queries are answered 64 at a time by a BIT-PARALLEL breadth-first search:
// every vertex carries one 64-bit mask (bit i = "reached by query i of this group"), so one pass over the edges advances all 64
// searches by one level. The graph is undirected (symmetric CSR), so a level can be computed by PULLING:
//   next[v] = (OR of frontier[u] over the neighbours u of v) & ~seen[v]
// which needs no atomics. Scratch (seen / frontier / next, 24 bytes per vertex, plus a few counters) is allocated once per graph
// and cleared per group of queries. The host only reads a tiny 8-byte flag per level to decide whether to continue.
typedef unsigned long long u64;

struct Graph {
    int n = 0, m = 0;
    int *row = nullptr, *col = nullptr;
    u64 *seen = nullptr, *fr = nullptr, *nx = nullptr;
    int* flags = nullptr;                                   // [0] = something changed, [1] = queries still unanswered
    int *qs = nullptr, *qd = nullptr, *qout = nullptr; size_t qcap = 0;
};

__global__ void k_seed(const int* src, int c, u64* fr, u64* seen, int* out) {
    int i = threadIdx.x;
    if (i < c) {
        atomicOr(&fr[src[i]], 1ull << i);
        atomicOr(&seen[src[i]], 1ull << i);
        out[i] = -1;
    }
}

__global__ void k_level(const int* row, const int* col, const u64* fr, u64* nx, u64* seen, int n, int* flags) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    u64 a = 0;
    for (int e = row[v]; e < row[v + 1]; ++e) a |= fr[col[e]];
    a &= ~seen[v];
    nx[v] = a;
    if (a) { seen[v] |= a; flags[0] = 1; }
}

__global__ void k_capture(const int* dst, int c, const u64* seen, int level, int* out, int* flags) {
    int i = threadIdx.x;
    if (i < c) {
        if (out[i] < 0 && ((seen[dst[i]] >> i) & 1)) out[i] = level;
        if (out[i] < 0) atomicAdd(&flags[1], 1);
    }
}

// out[i] += number of vertices whose mask has bit i; one warp counts a span of vertices with ballots, no shared memory
__global__ void k_count(const u64* seen, int n, int span, int* out) {
    int lane = threadIdx.x & 31;
    long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long beg = w * span, end = min((long long)n, beg + span);
    int acc0 = 0, acc1 = 0;
    for (long long base = beg; base < end; base += 32) {
        u64 x = base + lane < end ? seen[base + lane] : 0ull;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int c0 = __popc(__ballot_sync(0xffffffffu, (x >> i) & 1ull));
            int c1 = __popc(__ballot_sync(0xffffffffu, (x >> (32 + i)) & 1ull));
            if (lane == i) { acc0 += c0; acc1 += c1; }
        }
    }
    if (acc0) atomicAdd(&out[lane], acc0);
    if (acc1) atomicAdd(&out[lane + 32], acc1);
}

Graph* graph_load(int n, int m, const int* h_row_ptr, const int* h_col_idx) {
    Graph* g = new Graph;
    g->n = n; g->m = m;
    cudaMalloc(&g->row, (size_t)(n + 1) * 4);
    cudaMalloc(&g->col, (size_t)std::max(m, 1) * 4);
    cudaMemcpy(g->row, h_row_ptr, (size_t)(n + 1) * 4, cudaMemcpyHostToDevice);
    if (m) cudaMemcpy(g->col, h_col_idx, (size_t)m * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&g->seen, (size_t)n * 8); cudaMalloc(&g->fr, (size_t)n * 8); cudaMalloc(&g->nx, (size_t)n * 8);
    cudaMalloc(&g->flags, 8 * sizeof(int));
    return g;
}

static void ensure_q(Graph* g, size_t q) {
    if (q <= g->qcap) return;
    size_t nc = std::max<size_t>({q, g->qcap * 2, 256});
    cudaFree(g->qs); cudaFree(g->qd); cudaFree(g->qout);
    cudaMalloc(&g->qs, nc * 4); cudaMalloc(&g->qd, nc * 4); cudaMalloc(&g->qout, nc * 4);
    g->qcap = nc;
}

static void start_group(Graph* g, int off, int c) {
    cudaMemsetAsync(g->seen, 0, (size_t)g->n * 8);
    cudaMemsetAsync(g->fr, 0, (size_t)g->n * 8);
    k_seed<<<1, 64>>>(g->qs + off, c, g->fr, g->seen, g->qout + off);
}

void graph_bfs_dist(Graph* g, int q, const int* h_src, const int* h_dst, int* h_out) {
    if (q <= 0) return;
    ensure_q(g, q);
    cudaMemcpyAsync(g->qs, h_src, (size_t)q * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(g->qd, h_dst, (size_t)q * 4, cudaMemcpyHostToDevice);
    int blocks = (g->n + 255) / 256;
    for (int off = 0; off < q; off += 64) {
        int c = std::min(64, q - off);
        start_group(g, off, c);
        k_capture<<<1, 64>>>(g->qd + off, c, g->seen, 0, g->qout + off, g->flags);      // src == dst
        u64 *fr = g->fr, *nx = g->nx;
        for (int level = 1; level <= g->n; ++level) {
            cudaMemsetAsync(g->flags, 0, 8);
            k_level<<<blocks, 256>>>(g->row, g->col, fr, nx, g->seen, g->n, g->flags);
            k_capture<<<1, 64>>>(g->qd + off, c, g->seen, level, g->qout + off, g->flags);
            std::swap(fr, nx);
            int f[2];
            cudaMemcpy(f, g->flags, 8, cudaMemcpyDeviceToHost);
            if (!f[0] || f[1] == 0) break;                    // nothing new anywhere, or every query has its answer
        }
    }
    cudaMemcpy(h_out, g->qout, (size_t)q * 4, cudaMemcpyDeviceToHost);
}

void graph_khop_count(Graph* g, int q, const int* h_src, int k, int* h_out) {
    if (q <= 0) return;
    ensure_q(g, q);
    cudaMemcpyAsync(g->qs, h_src, (size_t)q * 4, cudaMemcpyHostToDevice);
    int blocks = (g->n + 255) / 256;
    int span = 1024;
    int cblocks = (int)(((long long)g->n + span - 1) / span * 32 + 255) / 256;
    for (int off = 0; off < q; off += 64) {
        int c = std::min(64, q - off);
        start_group(g, off, c);
        cudaMemsetAsync(g->qout + off, 0, (size_t)c * 4);
        u64 *fr = g->fr, *nx = g->nx;
        for (int level = 1; level <= k && level <= g->n; ++level) {
            cudaMemsetAsync(g->flags, 0, 8);
            k_level<<<blocks, 256>>>(g->row, g->col, fr, nx, g->seen, g->n, g->flags);
            std::swap(fr, nx);
            int f[2];
            cudaMemcpy(f, g->flags, 8, cudaMemcpyDeviceToHost);
            if (!f[0]) break;
        }
        k_count<<<cblocks, 256>>>(g->seen, g->n, span, g->qout + off);
    }
    cudaMemcpy(h_out, g->qout, (size_t)q * 4, cudaMemcpyDeviceToHost);
}

void graph_destroy(Graph* g) {
    cudaFree(g->row); cudaFree(g->col); cudaFree(g->seen); cudaFree(g->fr); cudaFree(g->nx); cudaFree(g->flags);
    cudaFree(g->qs); cudaFree(g->qd); cudaFree(g->qout);
    delete g;
}
