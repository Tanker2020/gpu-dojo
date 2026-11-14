# T14 mistake: the maximum starts at 0 instead of -inf. For a row whose scores are
# all negative, every exp underflows to 0 and the sum is 0, so the output is nan.
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    m = tl.maximum(tl.max(x, axis=0), 0.0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


def softmax_rows(out, in_, rows, cols):
    BLOCK_SIZE = triton.next_power_of_2(cols)
    num_warps = 8 if BLOCK_SIZE >= 2048 else 4
    softmax_rows_kernel[(rows,)](out, in_, rows, cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
