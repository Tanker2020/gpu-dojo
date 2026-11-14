# Puzzle T14 - Softmax (naive version: a 32-lane block-stride loop)
#
# Correct, but every row is walked 32 columns at a time. Each pass over the row needs
# n_cols / 32 iterations; the block is 32 elements, one warp's worth, while the
# program has four warps. The measured curve in the lesson shows what the small block
# costs against one load of the whole row.
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    base = row * n_cols

    running = tl.full([BLOCK_SIZE], -float("inf"), tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):              # pass 1: the row maximum
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        running = tl.maximum(running, x)
    m = tl.max(running, axis=0)

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):              # pass 2: the sum of the exps
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        acc += tl.exp(x - m)
    s = tl.sum(acc, axis=0)

    for start in range(0, n_cols, BLOCK_SIZE):              # pass 3: normalize
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        tl.store(out_ptr + base + offsets, tl.exp(x - m) / s, mask=mask)


def softmax_rows(out, in_, rows, cols):
    BLOCK_SIZE = 32
    softmax_rows_kernel[(rows,)](out, in_, rows, cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
