# T07 mistake: one extra store past the end of out.
#
# Every row sum is right, but program 0 also writes a second value at out[n_rows].
# That is outside the output buffer, and the checker's guard zone records it.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    tl.store(out_ptr + row, total, mask=row < n_rows)
    tl.store(out_ptr + n_rows, total, mask=row == 0)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
