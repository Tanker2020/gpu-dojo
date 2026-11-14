// Mistake for p20: the block indices are not swapped for the output tile
// Puzzle 20 — Transpose (reference solution)

__global__ void transpose(float* out, const float* in, int rows, int cols) {
    // 32 x 33 floats: the extra column ("padding") makes the column reads in step 2 conflict-free.
    __shared__ float tile[TILE][TILE + 1];

    // ---- Step 1: read a TILE x TILE tile of `in`, coalesced ----
    // threadIdx.x walks along a row of `in`, so a warp reads 32 consecutive floats = one 128-byte segment.
    int col = blockIdx.x * TILE + threadIdx.x;
    int row0 = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {             // 4 rows per thread
        int row = row0 + j;
        if (row < rows && col < cols)                        // guard the work, not the barrier
            tile[threadIdx.y + j][threadIdx.x] = in[row * cols + col];
    }

    __syncthreads();   // the whole tile must be in shared memory before anyone reads a transposed element

    // ---- Step 2: write the tile to `out`, also coalesced ----
    // The tile of `out` starts at (out-row = blockIdx.x * TILE, out-col = blockIdx.y * TILE): block indices swap.
    // threadIdx.x again runs along a row of `out`, so the global writes are 32 consecutive floats.
    // The price: we read the shared tile "sideways", tile[threadIdx.x][...]. Without the +1 padding all 32
    // lanes would sit in the same bank.
    int out_col = blockIdx.x * TILE + threadIdx.x;           // = original row index
    int out_row0 = blockIdx.y * TILE + threadIdx.y;          // = original column index
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int out_row = out_row0 + j;
        if (out_row < cols && out_col < rows)
            out[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y + j];
    }
}
