#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Directed graph in CSR form: the out-neighbours of vertex v are col_idx[row_ptr[v] .. row_ptr[v+1]-1] (row_ptr has V+1 entries,
// col_idx has E entries; self-loops and duplicate edges can occur). dist[v] = number of edges on a shortest path from `source`
// to v, or -1 if v cannot be reached.
void solve(const int* row_ptr, const int* col_idx, int* dist, int V, int E, int source) {
    // TODO: launch your kernel(s)
}
