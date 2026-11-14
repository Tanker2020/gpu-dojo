#include <cuda_runtime.h>
#include <cstddef>

// A graph query service. The graph is UNDIRECTED, given in CSR form as HOST arrays: vertex v's neighbours are
// col_idx[row_ptr[v] .. row_ptr[v+1]-1]; every edge appears in both endpoints' lists; the lists may contain duplicates and self-loops.
//
//   graph_load(n, m, row_ptr, col_idx)      n vertices (0..n-1), m = row_ptr[n] adjacency entries. Upload the graph here, ONCE.
//   graph_bfs_dist(g, q, src, dst, out)     for every i: out[i] = number of edges on a shortest path from src[i] to dst[i], or -1
//                                           if there is none (src[i] == dst[i] gives 0). q may be 0 or large (up to 100,000).
//   graph_khop_count(g, q, src, k, out)     for every i: out[i] = the number of vertices within k edges of src[i], src[i] included
//                                           (k >= 0; k = 0 gives 1; k can exceed the graph's diameter).
//   graph_destroy(g)
//
// All results are written to HOST arrays and complete when the call returns. Budget: the graph crosses PCIe once per load,
// queries bring only their ids, scratch memory is O(n) (never O(q x n)), allocations do not grow with the number of queries.
struct Graph {
    // TODO
};

Graph* graph_load(int n, int m, const int* h_row_ptr, const int* h_col_idx) {
    // TODO
    return new Graph;
}

void graph_bfs_dist(Graph* g, int q, const int* h_src, const int* h_dst, int* h_out) {
    // TODO
}

void graph_khop_count(Graph* g, int q, const int* h_src, int k, int* h_out) {
    // TODO
}

void graph_destroy(Graph* g) {
    delete g;
}
