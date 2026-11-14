import math
import triton
import triton.language as tl


@triton.jit
def rope_kernel(x_ptr, pos_ptr, out_ptr, nh, d, half, log2base,
                BH: tl.constexpr, BI: tl.constexpr):
    s = tl.program_id(0)
    h = tl.arange(0, BH)[:, None]
    i = tl.arange(0, BI)[None, :]
    mask = (h < nh) & (i < half)
    freq = tl.exp2(-2.0 * i.to(tl.float32) / d * log2base)
    angle = tl.load(pos_ptr + s).to(tl.float32) * freq
    c = tl.cos(angle)
    sn = tl.sin(angle)
    base = s.to(tl.int64) * nh * d
    off = base + h.to(tl.int64) * d + i.to(tl.int64)
    a = tl.load(x_ptr + off, mask=mask, other=0.0)
    b = tl.load(x_ptr + off + half, mask=mask, other=0.0)
    tl.store(out_ptr + off, a * c - b * sn, mask=mask)
    tl.store(out_ptr + off + half, b * c + a * sn, mask=mask)


def solve(x, pos, out, S, NH, D, base):
    half = D // 2
    rope_kernel[(S,)](x, pos, out, NH, D, half, math.log2(base),
                      BH=triton.next_power_of_2(NH), BI=triton.next_power_of_2(half))
