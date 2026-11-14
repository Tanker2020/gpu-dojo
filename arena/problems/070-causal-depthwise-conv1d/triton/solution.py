import triton
import triton.language as tl


@triton.jit
def causal_conv_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, c, l, k,
                       BL: tl.constexpr, BK: tl.constexpr):
    base = tl.program_id(0) * BL
    ch = tl.program_id(1)
    batch = tl.program_id(2)
    t = base + tl.arange(0, BL)
    taps = tl.arange(0, BK)
    src = t[:, None] - (k - 1) + taps[None, :]
    mask = (t[:, None] < l) & (taps[None, :] < k) & (src >= 0)
    x = tl.load(x_ptr + (batch.to(tl.int64) * c + ch) * l + src,
                mask=mask, other=0.0)
    weight = tl.load(w_ptr + ch.to(tl.int64) * k + taps, mask=taps < k, other=0.0)
    acc = tl.sum(x * weight[None, :], axis=1) + tl.load(bias_ptr + ch)
    tl.store(y_ptr + (batch.to(tl.int64) * c + ch) * l + t, acc, mask=t < l)


def solve(x, w, bias, y, batch, C, L, K):
    BL, BK = 128, 16
    causal_conv_kernel[(triton.cdiv(L, BL), C, batch)](
        x, w, bias, y, C, L, K, BL=BL, BK=BK)
