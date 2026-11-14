# T07 mistake: the grid counts columns instead of rows.
#
# With more columns than rows the extra programs store past the end of out. With
# fewer columns some rows are never summed. The 4 x 6 test starts six programs for
# an output of four values, and the checker finds the write.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_sum_kernel[(n_cols,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
