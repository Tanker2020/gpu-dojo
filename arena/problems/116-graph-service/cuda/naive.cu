#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

// Design 1: the graph stays on the device and the scratch is reused, but the queries are answered ONE AT A TIME: a classic
// level-synchronous BFS per query (a thread per vertex checks "is my distance == level", relaxes its neighbours), with the host
// reading a flag after every level to decide whether to go on. Correct and inside every limit; a batch of q queries costs
// q x levels x (launch + flag round trip) and each level scans all n vertices.
struct Graph {
    int n = 0, m = 0;
    int *row = nullptr, *col = nullptr;
    int* dist = nullptr;
    int* flags = nullptr;                                   // [0] = something changed, [1] = dist[dst]
    int *qs = nullptr, *qd = nullptr, *qout = nullptr; size_t qcap = 0;
};

__global__ void k_set(int* dist, int src) { dist[src] = 0; }

__global__ void k_expand(const int* row, const int* col, int* dist, int n, int level, int* flags) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n || dist[v] != level) return;
    for (int e = row[v]; e < row[v + 1]; ++e) {
        int u = col[e];
        if (dist[u] < 0) { dist[u] = level + 1; flags[0] = 1; }
    }
}

__global__ void k_probe(const int* dist, int dst, int* flags) { flags[1] = dist[dst]; }

__global__ void k_count(const int* dist, int n, int* out) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned m = __ballot_sync(0xffffffffu, v < n && dist[v] >= 0);
    if ((threadIdx.x & 31) == 0 && m) atomicAdd(out, __popc(m));
}

Graph* graph_load(int n, int m, const int* h_row_ptr, const int* h_col_idx) {
    Graph* g = new Graph;
    g->n = n; g->m = m;
    cudaMalloc(&g->row, (size_t)(n + 1) * 4);
    cudaMalloc(&g->col, (size_t)std::max(m, 1) * 4);
    cudaMemcpy(g->row, h_row_ptr, (size_t)(n + 1) * 4, cudaMemcpyHostToDevice);
    if (m) cudaMemcpy(g->col, h_col_idx, (size_t)m * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&g->dist, (size_t)n * 4);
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

void graph_bfs_dist(Graph* g, int q, const int* h_src, const int* h_dst, int* h_out) {
    if (q <= 0) return;
    ensure_q(g, q);
    int blocks = (g->n + 255) / 256;
    for (int i = 0; i < q; ++i) {
        cudaMemsetAsync(g->dist, 0xFF, (size_t)g->n * 4);
        k_set<<<1, 1>>>(g->dist, h_src[i]);
        int result = (h_src[i] == h_dst[i]) ? 0 : -1;
        for (int level = 0; result < 0 && level < g->n; ++level) {
            cudaMemsetAsync(g->flags, 0, 8);
            k_expand<<<blocks, 256>>>(g->row, g->col, g->dist, g->n, level, g->flags);
            k_probe<<<1, 1>>>(g->dist, h_dst[i], g->flags);
            int f[2];
            cudaMemcpy(f, g->flags, 8, cudaMemcpyDeviceToHost);
            if (f[1] >= 0) { result = f[1]; break; }
            if (!f[0]) break;
        }
        h_out[i] = result;
    }
}

void graph_khop_count(Graph* g, int q, const int* h_src, int k, int* h_out) {
    if (q <= 0) return;
    ensure_q(g, q);
    int blocks = (g->n + 255) / 256;
    for (int i = 0; i < q; ++i) {
        cudaMemsetAsync(g->dist, 0xFF, (size_t)g->n * 4);
        k_set<<<1, 1>>>(g->dist, h_src[i]);
        for (int level = 0; level < k && level < g->n; ++level) {
            cudaMemsetAsync(g->flags, 0, 8);
            k_expand<<<blocks, 256>>>(g->row, g->col, g->dist, g->n, level, g->flags);
            int f[2];
            cudaMemcpy(f, g->flags, 8, cudaMemcpyDeviceToHost);
            if (!f[0]) break;
        }
        cudaMemsetAsync(g->qout + i, 0, 4);
        k_count<<<blocks, 256>>>(g->dist, g->n, g->qout + i);
    }
    cudaMemcpy(h_out, g->qout, (size_t)q * 4, cudaMemcpyDeviceToHost);
}

void graph_destroy(Graph* g) {
    cudaFree(g->row); cudaFree(g->col); cudaFree(g->dist); cudaFree(g->flags);
    cudaFree(g->qs); cudaFree(g->qd); cudaFree(g->qout);
    delete g;
}
