#include <cuda_runtime.h>

// Topology-driven BFS: no queue. Every level launches one thread per VERTEX; a thread whose vertex is on the current level scans
// its edges and writes level + 1 to the unvisited neighbours (all writers store the same value, so no atomics are needed). The host
// copies a "something changed" flag back after every level to decide whether to continue.
__global__ void level_kernel(const int* rp, const int* ci, int* dist, int V, int level, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V || dist[v] != level) return;
    for (int e = rp[v]; e < rp[v + 1]; ++e) {
        int u = ci[e];
        if (dist[u] == -1) { dist[u] = level + 1; *changed = 1; }
    }
}
__global__ void init(int* dist, int V, int source) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) dist[v] = (v == source) ? 0 : -1;
}

void solve(const int* row_ptr, const int* col_idx, int* dist, int V, int E, int source) {
    int* changed;
    cudaMalloc(&changed, sizeof(int));
    init<<<(V + 255) / 256, 256>>>(dist, V, source);
    for (int level = 0;; ++level) {
        cudaMemset(changed, 0, sizeof(int));
        level_kernel<<<(V + 255) / 256, 256>>>(row_ptr, col_idx, dist, V, level, changed);
        int h = 0;
        cudaMemcpy(&h, changed, sizeof(int), cudaMemcpyDeviceToHost);
        if (!h) break;
    }
    cudaFree(changed);
}
