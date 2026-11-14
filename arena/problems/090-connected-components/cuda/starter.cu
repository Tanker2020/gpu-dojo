#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// An undirected graph with V vertices (0 .. V-1) and E edges; edge e joins eu[e] and ev[e]. Self-loops and duplicate edges can occur.
// Write to labels[v] a component label for every vertex: two vertices get the same label if and only if they are connected by a path.
// The label values are up to you (any 32-bit integers).
void solve(const int* eu, const int* ev, int* labels, int V, int E) {
    // TODO: launch your kernel(s)
}
