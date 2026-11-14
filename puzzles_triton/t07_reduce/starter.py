# Puzzle T07 - Reductions
#
# Sum every row of a row-major matrix: out[r] = a[r, 0] + ... + a[r, n_cols - 1].
# One program handles one row. n_cols is not a power of two, so the last lanes of the
# block hold no column. A lane with no column must add 0.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 6 lines): one program per row, a masked load that gives
    # the lanes past the row the value 0.0, tl.sum, and a masked store
    pass


def row_sum(out, a, n_rows, n_cols):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, compute the grid, launch the kernel
    pass
