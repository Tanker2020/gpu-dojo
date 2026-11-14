// Puzzle 14 — Row Sum
//
// `a` is a rows x cols matrix (row-major). out[r] = sum of row r.
// The harness launches one block per row: <<<rows, TPB>>>. The row can be longer
// or shorter than TPB, so every thread may have to handle several columns.
// No atomics.
//
// TPB (threads per block) is defined by the harness as 256. Do not redefine it.

__global__ void row_sum(float* out, const float* a, int rows, int cols) {
    // FILL ME IN (roughly 15 lines)
}
