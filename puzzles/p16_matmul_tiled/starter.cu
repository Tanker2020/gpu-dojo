// Puzzle 16 — Tiled Matrix Multiply
//
// Same problem as puzzle 15: C (M x N) = A (M x K) * B (K x N), row-major floats.
// This time the block cooperates through shared memory: for each TILE-wide slice of K,
// load a TILE x TILE tile of A and of B into __shared__ arrays, synchronise, accumulate
// from shared memory, synchronise again.
//
// TILE is defined by the harness as 16. Do not redefine it.
// Launch: block (TILE, TILE), grid (ceil(N/TILE), ceil(M/TILE)). x is the column, y is the row.
// Matrix sizes need not be multiples of TILE: handle partial tiles without skipping any barrier.

__global__ void matmul_tiled(float* C, const float* A, const float* B, int M, int N, int K) {
    // FILL ME IN (roughly 20 lines)
}
