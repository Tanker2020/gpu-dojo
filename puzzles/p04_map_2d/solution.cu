// Puzzle 04 — Map 2D (reference solution)

__global__ void add_ten_2d(float* out, const float* a, int size) {
    int col = threadIdx.x;  // x runs along a row: neighbouring threads touch neighbouring addresses
    int row = threadIdx.y;
    // The block is T x T with T > size, so BOTH coordinates need a guard.
    if (row < size && col < size) {
        int idx = row * size + col;  // row-major flattening
        out[idx] = a[idx] + 10.0f;
    }
}
