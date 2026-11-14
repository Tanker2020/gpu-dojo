# This naive version is slower because each output lane performs its own serial
# dot product, reloading X and W from global memory for every feature. It does
# not use tl.dot or reuse a tile of inputs or weights.
import triton
import triton.language as tl


@triton.jit
def linear_relu_naive_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, batch, in_f, out_f,
                             BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = batch * out_f
    mask = idx < total
    b = idx // out_f
    o = idx % out_f
    acc = tl.load(bias_ptr + o, mask=mask, other=0.0)
    for k in range(0, in_f):
        x = tl.load(x_ptr + b.to(tl.int64) * in_f + k, mask=mask, other=0.0)
        w = tl.load(w_ptr + o.to(tl.int64) * in_f + k, mask=mask, other=0.0)
        acc += x * w
    acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + idx.to(tl.int64), acc, mask=mask)


def solve(X, W, bias, Y, batch, in_f, out_f):
    BLOCK = 128
    linear_relu_naive_kernel[(triton.cdiv(batch * out_f, BLOCK),)](
        X, W, bias, Y, batch, in_f, out_f, BLOCK=BLOCK)
