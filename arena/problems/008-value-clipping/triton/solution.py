import triton
import triton.language as tl


@triton.jit
def clip_kernel(x_ptr, out_ptr, lo, hi, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.minimum(tl.maximum(x, lo), hi), mask=mask)


def solve(x, out, lo, hi, N):
    BLOCK = 1024
    clip_kernel[(triton.cdiv(N, BLOCK),)](x, out, lo, hi, N, BLOCK=BLOCK)
