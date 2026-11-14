"""Sparse matrix-vector product in CSR form: y = A x.

row_ptr is int32 (M + 1,), col_idx is int32 (nnz,), values is float32 (nnz,),
x is float32 (N,), y is float32 (M,) and starts uninitialized. M, N and nnz are
Python ints; nnz is derived from row_ptr[nnz] semantics and is passed for
convenience. Row r owns the nonzeros j in [row_ptr[r], row_ptr[r + 1]); a row
may be empty (write 0) or have tens of thousands of entries.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch sparse operation or matmul may compute y on the host.
"""
# This naive version is slower because it accumulates one scalar at a time.
# A row with 50,000 nonzeros executes 50,000 scalar loop iterations, while the
# solution handles 32 of them per iteration with one vector load.
import triton
import triton.language as tl


@triton.jit
def spmv_serial_kernel(row_ptr, col_ptr, val_ptr, x_ptr, y_ptr, M, N):
    r = tl.program_id(0)
    start = tl.load(row_ptr + r)
    end = tl.load(row_ptr + r + 1)
    acc = 0.0
    for j in range(start, end):
        c = tl.load(col_ptr + j)
        v = tl.load(val_ptr + j)
        acc += v * tl.load(x_ptr + c)
    tl.store(y_ptr + r, acc)


def solve(row_ptr, col_idx, values, x, y, M, N, nnz):
    spmv_serial_kernel[(M,)](row_ptr, col_idx, values, x, y, M, N)
