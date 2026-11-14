import triton
import triton.language as tl


@triton.jit
def maxpool_kernel(input_ptr, out_ptr, total, h, w, k, s, p, oh, ow, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane_size = oh * ow
    plane = idx // plane_size
    rem = idx % plane_size
    oy = rem // ow
    ox = rem % ow
    acc = tl.full((BLOCK,), -float("inf"), tl.float32)
    for ky in range(0, k):
        iy = oy * s - p + ky
        for kx in range(0, k):
            ix = ox * s - p + kx
            m = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
            v = tl.load(input_ptr + plane.to(tl.int64) * h * w + iy.to(tl.int64) * w + ix.to(tl.int64),
                        mask=m, other=-float("inf"))
            acc = tl.maximum(acc, v)
    tl.store(out_ptr + idx.to(tl.int64), acc, mask=idx < total)


def solve(inp, out, N, C, H, W, K, S, P):
    OH = (H + 2 * P - K) // S + 1
    OW = (W + 2 * P - K) // S + 1
    BLOCK = 1024
    total = N * C * OH * OW
    maxpool_kernel[(triton.cdiv(total, BLOCK),)](inp, out, total, H, W, K, S, P, OH, OW, BLOCK=BLOCK)
