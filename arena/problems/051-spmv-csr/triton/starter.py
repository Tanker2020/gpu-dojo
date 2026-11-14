"""Sparse matrix-vector product in CSR form: y = A x.

row_ptr is int32 (M + 1,), col_idx is int32 (nnz,), values is float32 (nnz,),
x is float32 (N,), y is float32 (M,) and starts uninitialized. M, N and nnz are
Python ints; nnz is derived from row_ptr[nnz] semantics and is passed for
convenience. Row r owns the nonzeros j in [row_ptr[r], row_ptr[r + 1]); a row
may be empty (write 0) or have tens of thousands of entries.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch sparse operation or matmul may compute y on the host.
"""
import triton
import triton.language as tl


@triton.jit
def spmv_kernel(row_ptr, col_ptr, val_ptr, x_ptr, y_ptr, M, N, BLOCK: tl.constexpr):
    # TODO: one program per row. Read the row's bounds from row_ptr, then
    # accumulate values[j] * x[col_idx[j]] over the row in BLOCK-sized steps
    # with a mask at the end. An empty row must still store 0.
    r = tl.program_id(0)
    tl.store(y_ptr + r, 0.0)


def solve(row_ptr, col_idx, values, x, y, M, N, nnz):
    BLOCK = 32
    spmv_kernel[(M,)](row_ptr, col_idx, values, x, y, M, N, BLOCK=BLOCK)
