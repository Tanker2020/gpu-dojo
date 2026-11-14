# T15 mistake: the squared deviation of an empty lane is not masked. A lane past
# n_cols holds x = 0, so it adds (0 - mean)^2 to the variance.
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
        d = x - mean                                     # the masked lanes are not zeroed
        var_acc += d * d
    var = tl.sum(var_acc, axis=0) / n_cols
    inv = 1.0 / tl.sqrt(var + eps)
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
    layer_norm_kernel[(rows,)](out, x, w, b, rows, cols, 1e-5, BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
