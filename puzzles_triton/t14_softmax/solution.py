# Puzzle T14 - Softmax (reference solution)
#
# One program per row. The whole row fits one block: BLOCK_SIZE is the next power of
# two at least n_cols. The lanes past the row load -inf, the identity of max, so they
# cannot win the maximum and exp(-inf - m) is 0, which adds nothing to the sum.
# Subtracting the row maximum keeps every exponent at or below 0, so exp cannot
# overflow even when the scores are large.
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)                      # the row maximum, in every lane
    e = tl.exp(x - m)                           # 0 for every lane past the row
    s = tl.sum(e, axis=0)                       # at least 1, so it cannot be 0
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


def softmax_rows(out, in_, rows, cols):
    BLOCK_SIZE = triton.next_power_of_2(cols)
    num_warps = 8 if BLOCK_SIZE >= 2048 else 4
    softmax_rows_kernel[(rows,)](out, in_, rows, cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
