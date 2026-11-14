# Puzzle T04 - 2D map (reference solution)
#
# Rows and columns get their own program id and their own vector. Adding [:, None] to the row
# vector and [None, :] to the column vector turns the two 1D vectors into one 2D block.
import triton
import triton.language as tl


@triton.jit
def add_ten_2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)   # (BLOCK_X,) column numbers of this block
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)   # (BLOCK_Y,) row numbers of this block
    offs = rows[:, None] * n_cols + cols[None, :]                # (BLOCK_Y, BLOCK_X) one offset per element
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)   # False past the right or bottom edge
    x = tl.load(a_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + 10.0, mask=mask)


def add_ten_2d(out, a, n_rows, n_cols):
    BLOCK_X, BLOCK_Y = 64, 4
    grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))   # (columns, rows)
    add_ten_2d_kernel[grid](out, a, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
