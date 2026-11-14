# T14 mistake: exp(x) without subtracting the row maximum. Large scores overflow to
# inf and inf / inf is nan.
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


def softmax_rows(out, in_, rows, cols):
    BLOCK_SIZE = triton.next_power_of_2(cols)
    num_warps = 8 if BLOCK_SIZE >= 2048 else 4
    softmax_rows_kernel[(rows,)](out, in_, rows, cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
