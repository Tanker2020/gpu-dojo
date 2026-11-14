// Puzzle 16 — Tiled Matrix Multiply (reference solution)

__global__ void matmul_tiled(float* C, const float* A, const float* B, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < tiles; ++t) {
        int ak = t * TILE + tx;   // column of A this thread loads
        int bk = t * TILE + ty;   // row of B this thread loads
        // Every thread loads one element of each tile. Out-of-range elements become 0,
        // which adds nothing to the dot product (every thread still reaches the barriers).
        As[ty][tx] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bs[ty][tx] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();                 // (1) the tiles must be complete before anyone reads them

        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                 // (2) everyone must be done reading before the next iteration overwrites
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
