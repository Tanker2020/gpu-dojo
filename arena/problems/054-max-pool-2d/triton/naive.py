
# This naive version is slower because one program computes one output pixel
# with scalar loads over the whole K x K window.
import triton
import triton.language as tl


@triton.jit
def maxpool_naive_kernel(input_ptr, out_ptr, h, w, k, s, p, oh, ow):
    idx = tl.program_id(0)
    plane_size = oh * ow
    plane = idx // plane_size
    rem = idx % plane_size
    oy = rem // ow
    ox = rem % ow
    acc = -float("inf")
    for ky in range(0, k):
        iy = oy * s - p + ky
        for kx in range(0, k):
            ix = ox * s - p + kx
            if iy >= 0 and iy < h and ix >= 0 and ix < w:
                v = tl.load(input_ptr + plane.to(tl.int64) * h * w + iy.to(tl.int64) * w + ix.to(tl.int64))
                acc = tl.maximum(acc, v)
    tl.store(out_ptr + idx.to(tl.int64), acc)


def solve(inp, out, N, C, H, W, K, S, P):
    OH = (H + 2 * P - K) // S + 1
    OW = (W + 2 * P - K) // S + 1
    maxpool_naive_kernel[(N * C * OH * OW,)](inp, out, H, W, K, S, P, OH, OW)
