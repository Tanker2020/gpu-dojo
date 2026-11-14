# T07 mistake: the masked lanes load 1.0 instead of 0.0.
#
# The load is masked, so no memory past the row is touched, but every lane without a
# column now adds 1.0 to the row sum. 0.0 is the value that changes nothing.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=1.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
