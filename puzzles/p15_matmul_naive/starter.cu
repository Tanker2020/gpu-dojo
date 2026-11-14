// Puzzle 15 — Naive Matrix Multiply
//
// C (M x N) = A (M x K) * B (K x N). All matrices are row-major floats:
//   A[i][k] = A[i*K + k]     B[k][j] = B[k*N + j]     C[i][j] = C[i*N + j]
// Each thread computes ONE element of C:  C[row][col] = sum over k of A[row][k] * B[k][col].
//
// The harness launches a 2D grid of 16 x 16 blocks: block (16, 16),
// grid (ceil(N/16), ceil(M/16)). x is the column, y is the row.

__global__ void matmul_naive(float* C, const float* A, const float* B, int M, int N, int K) {
    // FILL ME IN (roughly 8 lines)
}
