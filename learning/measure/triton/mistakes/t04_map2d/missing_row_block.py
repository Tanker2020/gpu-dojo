# Wrong: tl.program_id(1) is never used, so every row block works on the first rows of the matrix.
import triton
import triton.language as tl


@triton.jit
def add_ten_2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    rows = tl.arange(0, BLOCK_Y)
    offs = rows[:, None] * n_cols + cols[None, :]
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    x = tl.load(a_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + 10.0, mask=mask)


def add_ten_2d(out, a, n_rows, n_cols):
    BLOCK_X, BLOCK_Y = 16, 4
    grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))
    add_ten_2d_kernel[grid](out, a, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
