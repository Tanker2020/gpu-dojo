# T07 mistake: column-major offsets on a row-major matrix.
#
# A row-major element sits at row * n_cols + col. This code multiplies the column by
# n_rows instead, so each program sums a diagonal of the matrix.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + cols * n_rows + row, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
