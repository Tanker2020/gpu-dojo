// Puzzle 05 — Broadcast
//
// `a` is a 1 x size row vector, `b` is a size x 1 column vector.
// Compute the size x size matrix (row-major):  out[row][col] = a[col] + b[row].
// The harness launches ONE block of dim3(T, T) threads with T > size.
// Use x for the column and y for the row.

__global__ void broadcast_add(float* out, const float* a, const float* b, int size) {
    // FILL ME IN (roughly 5 lines)
}
