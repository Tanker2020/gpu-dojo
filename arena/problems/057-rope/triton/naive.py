# This naive version is slower because one program owns one (token, head) and
# walks its D/2 pairs with scalar loads, recomputing cos/sin for every head
# instead of once per token.
import math
import triton
import triton.language as tl


@triton.jit
def rope_naive_kernel(x_ptr, pos_ptr, out_ptr, nh, d, half, log2base):
    idx = tl.program_id(0)
    s = idx // nh
    h = idx % nh
    p = tl.load(pos_ptr + s).to(tl.float32)
    base = (s.to(tl.int64) * nh + h) * d
    for i in range(0, half):
        freq = tl.exp2(-2.0 * i / d * log2base)
        angle = p * freq
        c = tl.cos(angle)
        sn = tl.sin(angle)
        a = tl.load(x_ptr + base + i)
        b = tl.load(x_ptr + base + half + i)
        tl.store(out_ptr + base + i, a * c - b * sn)
        tl.store(out_ptr + base + half + i, b * c + a * sn)


def solve(x, pos, out, S, NH, D, base):
    rope_naive_kernel[(S * NH,)](x, pos, out, NH, D, D // 2, math.log2(base))
