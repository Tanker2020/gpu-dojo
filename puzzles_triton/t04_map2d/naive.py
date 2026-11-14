# Puzzle T04 - 2D map (naive version: an 8 x 2 block, one sixteenth of the reference's 64 x 4)
#
# Correct, but each program covers 16 elements instead of 256. The GPU starts sixteen times as
# many programs, and each one uses only half a warp's width, so the same matrix takes longer.
import triton
import triton.language as tl


@triton.jit
def add_ten_2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    offs = rows[:, None] * n_cols + cols[None, :]
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    x = tl.load(a_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + 10.0, mask=mask)


def add_ten_2d(out, a, n_rows, n_cols):
    BLOCK_X, BLOCK_Y = 8, 2
    grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))
    add_ten_2d_kernel[grid](out, a, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
