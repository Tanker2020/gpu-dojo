#include <cuda_runtime.h>

__global__ void spmv_csr(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                         int M) {
    // TODO
}

// CSR matrix with M rows and N columns and nnz nonzeros:
//   row r owns the entries row_ptr[r] .. row_ptr[r+1]-1 of col_idx / values.
// y has M floats and is uninitialized: every element must be written (empty rows give 0).
void solve(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y, int M, int N,
           int nnz) {
    // TODO: choose a mapping from rows to threads and launch
}
