// Puzzle 20 — naive baseline (used by `pz.py verify`): read coalesced, write strided.

__global__ void transpose(float* out, const float* in, int rows, int cols) {
    int col = blockIdx.x * TILE + threadIdx.x;
    int row0 = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int row = row0 + j;
        if (row < rows && col < cols)
            out[col * rows + row] = in[row * cols + col];    // a warp writes 32 addresses `rows` floats apart
    }
}
