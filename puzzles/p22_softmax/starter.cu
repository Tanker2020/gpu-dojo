// Puzzle 22 — Softmax
//
// `in` and `out` are rows x cols row-major matrices. For every row x, compute
//     out[j] = exp(x[j] - max(x)) / sum_k exp(x[k] - max(x))
// Subtracting the row maximum does not change the result but stops exp() from overflowing
// (the checker uses inputs with magnitudes up to 300).
//
// Launch: ONE BLOCK PER ROW (grid = rows), 256 threads per block. A row can be shorter or longer
// than 256 elements, so let the threads stride across it.

__global__ void softmax_rows(float* out, const float* in, int rows, int cols) {
    // FILL ME IN (roughly 30 lines)
}
