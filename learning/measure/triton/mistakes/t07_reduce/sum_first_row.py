# T07 mistake: every program sums the first row.
#
# The row is used for the store but not for the load, so all n_rows outputs hold the
# sum of row 0.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
