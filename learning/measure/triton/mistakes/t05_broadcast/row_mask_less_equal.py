# Wrong: the row mask uses <= instead of <, so one extra row of the matrix is written.
import triton
import triton.language as tl


@triton.jit
def broadcast_add_kernel(out_ptr, a_ptr, b_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    cmask = cols < n_cols
    rmask = rows < n_rows
    row = tl.load(a_ptr + cols, mask=cmask)
    column = tl.load(b_ptr + rows, mask=rmask)
    offs = rows[:, None] * n_cols + cols[None, :]
    mask = (rows[:, None] <= n_rows) & cmask[None, :]
    tl.store(out_ptr + offs, column[:, None] + row[None, :], mask=mask)


def broadcast_add(out, a, b, n_rows, n_cols):
    BLOCK_X, BLOCK_Y = 32, 8
    grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))
    broadcast_add_kernel[grid](out, a, b, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
