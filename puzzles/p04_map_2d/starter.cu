// Puzzle 04 — Map 2D
//
// `a` is a size x size matrix stored row-major (element (row, col) lives at
// a[row * size + col]). Add 10 to every element.
// The harness launches ONE block of dim3(T, T) threads, where T > size,
// so some threads fall outside the matrix. Use x for the column and y for the row.

__global__ void add_ten_2d(float* out, const float* a, int size) {
    // FILL ME IN (roughly 5 lines)
}
