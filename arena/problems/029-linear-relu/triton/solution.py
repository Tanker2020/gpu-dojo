import triton
import triton.language as tl


@triton.jit
def linear_relu_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, batch, in_f, out_f,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, in_f, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + rows[:, None].to(tl.int64) * in_f + rk[None, :].to(tl.int64),
                    mask=(rows[:, None] < batch) & (rk[None, :] < in_f), other=0.0)
        w = tl.load(w_ptr + cols[:, None].to(tl.int64) * in_f + rk[None, :].to(tl.int64),
                    mask=(cols[:, None] < out_f) & (rk[None, :] < in_f), other=0.0)
        acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
    bias = tl.load(bias_ptr + cols, mask=cols < out_f, other=0.0)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    offs = rows[:, None].to(tl.int64) * out_f + cols[None, :].to(tl.int64)
    tl.store(y_ptr + offs, acc, mask=(rows[:, None] < batch) & (cols[None, :] < out_f))


def solve(X, W, bias, Y, batch, in_f, out_f):
    BM, BN, BK = 64, 64, 32
    linear_relu_kernel[(triton.cdiv(batch, BM), triton.cdiv(out_f, BN))](
        X, W, bias, Y, batch, in_f, out_f, BM=BM, BN=BN, BK=BK)
