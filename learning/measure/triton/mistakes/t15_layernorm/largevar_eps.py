# T15 mistake: eps is left out whenever the variance is above 2.0. The 3 x 1000
# test with values in [-2.5, 2.5] has a variance of about 2, so the wrong branch is
# taken and the answer is too large.
import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(out_ptr, x_ptr, w_ptr, b_ptr, n_rows, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    base = row * n_cols

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        acc += x
    mean = tl.sum(acc, axis=0) / n_cols

    var_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        d = tl.where(mask, x - mean, 0.0)
        var_acc += d * d
    var = tl.sum(var_acc, axis=0) / n_cols
    # WRONG on purpose: no eps for a large variance.
    inv = tl.where(var > 2.0, 1.0 / tl.sqrt(var), 1.0 / tl.sqrt(var + eps))

    for start in range(0, n_cols, BLOCK_SIZE):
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
