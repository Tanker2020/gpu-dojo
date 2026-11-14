# Puzzle T15 - Layer norm (reference solution)
#
# One program per row, three passes over the row in blocks of BLOCK_SIZE. The first
# pass adds the values for the mean, the second adds the squared deviations for the
# (biased) variance, and the third writes the normalized value. Lanes past n_cols load
# 0.0 and are divided out by using n_cols, not BLOCK_SIZE. The deviation of an empty
# lane is forced to 0 with tl.where, or it would add mean * mean to the variance.
import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(out_ptr, x_ptr, w_ptr, b_ptr, n_rows, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    base = row * n_cols

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):              # pass 1: the mean
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        acc += x
    mean = tl.sum(acc, axis=0) / n_cols

    var_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):              # pass 2: the variance
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        d = tl.where(mask, x - mean, 0.0)
        var_acc += d * d
    var = tl.sum(var_acc, axis=0) / n_cols
    inv = 1.0 / tl.sqrt(var + eps)

    for start in range(0, n_cols, BLOCK_SIZE):              # pass 3: normalize and scale
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        w = tl.load(w_ptr + offsets, mask=mask, other=0.0)
        b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
        d = tl.where(mask, x - mean, 0.0)
        tl.store(out_ptr + base + offsets, d * inv * w + b, mask=mask)


def layer_norm(out, x, w, b, rows, cols):
    BLOCK_SIZE = 4096
    layer_norm_kernel[(rows,)](out, x, w, b, rows, cols, 1e-5,
                               BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
