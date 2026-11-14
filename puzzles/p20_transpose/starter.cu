// Puzzle 20 — Transpose
//
// `in` is a rows x cols row-major matrix. Write its transpose to `out`, which is cols x rows:
//     out[c * rows + r] = in[r * cols + c]
//
// The harness defines TILE (32) and BLOCK_ROWS (8). Do not redefine them.
// Launch: block (TILE, BLOCK_ROWS) = (32, 8), grid (ceil(cols / TILE), ceil(rows / TILE)).
// Each block transposes one TILE x TILE tile, so each thread handles TILE / BLOCK_ROWS = 4 elements.
// Both the reads and the writes should be coalesced: stage the tile in shared memory.

__global__ void transpose(float* out, const float* in, int rows, int cols) {
    // FILL ME IN (roughly 15 lines)
}
