#include <cuda_runtime.h>
#include <cstddef>

// A sparse matrix builder: assemble a matrix from batches of COO entries, freeze it as CSR on the device, multiply by vectors.
// All arrays you receive are HOST pointers. Rows and columns are 0-based, rows * cols <= 2^40, at most 8,000,000 entries in total.
//
//   smb_create(rows, cols)
//   smb_add(m, r, c, v, n)       adds n entries (r[i], c[i], v[i]). The same (row, col) can occur many times, in this batch or in
//                                earlier ones: the values are SUMMED. n may be 0. Values are small integers or multiples of 1/4, so
//                                float sums are exact in any order and the judge compares results EXACTLY.
//   smb_finalize(m)              after this call, smb_nnz / smb_spmv / smb_get_csr reflect EVERYTHING added so far. It can be called
//                                again after more adds. A position that received entries stays in the matrix even if its sum is 0.
//   smb_nnz(m) -> int            the number of distinct (row, col) positions that received an entry (after the last finalize).
//   smb_spmv(m, x, y)            y = A x: x has `cols` floats, y has `rows` floats (the matrix as of the last finalize).
//   smb_get_csr(m, row_ptr, col_idx, vals)
//                                copies the CSR form to the host: row_ptr (rows + 1 ints), col_idx and vals (nnz each), columns
//                                strictly increasing within a row.
//   smb_destroy(m)
//
// Budget: each entry crosses PCIe once, only results come back, device memory proportional to the entries, a logarithmic number of
// cudaMalloc calls however many batches arrive.
struct SMB {
    // TODO
};

SMB* smb_create(int rows, int cols) {
    // TODO
    return new SMB;
}

void smb_add(SMB* m, const int* h_rows, const int* h_cols, const float* h_vals, int n) {
    // TODO
}

void smb_finalize(SMB* m) {
    // TODO
}

int smb_nnz(SMB* m) {
    // TODO
    return 0;
}

void smb_spmv(SMB* m, const float* h_x, float* h_y) {
    // TODO
}

void smb_get_csr(SMB* m, int* h_row_ptr, int* h_col_idx, float* h_vals) {
    // TODO
}

void smb_destroy(SMB* m) {
    delete m;
}
