#include <cuda_runtime.h>

// Naive: one thread per row. Correct, but a thread that owns a 50,000-nonzero row works alone for a long
// time while the rest of its warp (and block) waits, and the 32 threads of a warp read 32 different rows.
__global__ void spmv_csr(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                         int M) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    float sum = 0.f;
    for (int j = row_ptr[r]; j < row_ptr[r + 1]; ++j) sum += values[j] * x[col_idx[j]];
    y[r] = sum;
}

void solve(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y, int M, int N,
           int nnz) {
    int threads = 256;
    spmv_csr<<<(M + threads - 1) / threads, threads>>>(row_ptr, col_idx, values, x, y, M);
}
