#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// boxes: N x 4 floats (x1, y1, x2, y2), integer coordinates in [0, 512], x1 <= x2, y1 <= y2.  scores: N floats.  thr: a multiple of 1/16 in [0, 1].
// Greedy non-maximum suppression: visit the boxes by score descending (ties: lower index first); keep a box unless an already kept box suppresses it.
// Box j suppresses box i when inter(i, j) > thr * union(i, j) (area = (x2 - x1) * (y2 - y1); a pair of two zero-area boxes never suppresses).
// Output: keep[0 .. count-1] = the kept indices in visiting order, keep[count .. N-1] = -1;  count[0] = number kept.
void solve(const float* boxes, const float* scores, int* keep, int* count, int N, float thr) {
    // TODO: launch your kernel(s)
}
