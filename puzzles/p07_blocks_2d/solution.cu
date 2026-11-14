// Puzzle 07 — Blocks 2D (reference solution)

__global__ void add_ten_2d_blocks(float* out, const float* a, int rows, int cols) {
    // x spans columns, y spans rows; each uses the 1D global-index formula.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // Edge blocks overhang in either dimension, so check both.
    if (row < rows && col < cols) {
        int idx = row * cols + col;  // a row is `cols` elements wide
        out[idx] = a[idx] + 10.0f;
    }
}
