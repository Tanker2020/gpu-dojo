#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// points: P x D floats, queries: Q x D floats (row-major, integer-valued coordinates), nearest: Q ints (uninitialized).
// nearest[q] = index of the point with the smallest squared distance to query q; on ties the LOWEST index.
void solve(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    // TODO: launch your kernel(s)
}
