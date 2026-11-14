# Puzzle T05 - Broadcast (reference solution)
#
# a is a row vector: one value per column. b is a column vector: one value per row.
# [None, :] makes a (1, BLOCK_X) row and [:, None] makes b (BLOCK_Y, 1) column. Their sum is a
# (BLOCK_Y, BLOCK_X) block: Triton repeats each value along the other dimension, without more loads.
import triton
import triton.language as tl


@triton.jit
def broadcast_add_kernel(out_ptr, a_ptr, b_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)   # (BLOCK_X,)
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)   # (BLOCK_Y,)
    cmask = cols < n_cols
    rmask = rows < n_rows
    row = tl.load(a_ptr + cols, mask=cmask)                     # (BLOCK_X,) one value per column
    column = tl.load(b_ptr + rows, mask=rmask)                  # (BLOCK_Y,) one value per row
    offs = rows[:, None] * n_cols + cols[None, :]               # (BLOCK_Y, BLOCK_X)
    mask = rmask[:, None] & cmask[None, :]
    tl.store(out_ptr + offs, column[:, None] + row[None, :], mask=mask)


def broadcast_add(out, a, b, n_rows, n_cols):
    BLOCK_X, BLOCK_Y = 32, 8
    grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))   # (columns, rows)
    broadcast_add_kernel[grid](out, a, b, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
