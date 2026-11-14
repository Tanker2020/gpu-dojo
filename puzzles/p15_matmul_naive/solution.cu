// Puzzle 15 — Naive Matrix Multiply (reference solution)

__global__ void matmul_naive(float* C, const float* A, const float* B, int M, int N, int K) {
    // x = column, y = row. Consecutive threads of a warp (consecutive threadIdx.x) get
    // consecutive columns, so their reads of B[k*N + col] and writes of C are coalesced.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // The grid is rounded up to whole blocks, so edge threads may fall outside C.
    // No barrier below, so a plain guard around the work is fine.
    if (row < M && col < N) {
        float acc = 0.0f;                        // private running sum, kept in a register
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[k * N + col];   // 2 global loads per multiply-add
        C[row * N + col] = acc;                  // a single store at the end
    }
}
