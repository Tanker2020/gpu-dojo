#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// points: N x D ints (row-major), centroids_init: K x D ints. Run `iters` Lloyd iterations (exact integer arithmetic, see the statement)
// and write the final centroids (K x D) and the labels of the last iteration (N).
void solve(const int* points, const int* centroids_init, int* labels, int* centroids, int N, int K, int D, int iters) {
    // TODO: launch your kernel(s)
}
