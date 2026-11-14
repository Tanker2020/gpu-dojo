#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// W and D are V x V int matrices, row-major (element (i, j) at [i * V + j]).
// W[i][j] = weight of the directed edge i -> j, or INF = 1,000,000,000 when there is no such edge; W[i][i] = 0.
// Write to D[i][j] the length of the shortest path from i to j (D[i][i] = 0), or exactly INF if j cannot be reached from i.
void solve(const int* W, int* D, int V) {
    // TODO: launch your kernel(s)
}
