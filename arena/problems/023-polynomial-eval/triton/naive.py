# This naive version is slower because it evaluates every power with a library
# pow and sums the terms, instead of Horner's rule: D pow calls per point
# instead of D multiply-adds, and no coefficient reuse.
import triton
import triton.language as tl


@triton.jit
def poly_pow_kernel(coeff_ptr, x_ptr, out_ptr, d, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(x_ptr + i.to(tl.int64), mask=mask)
    s = tl.zeros((BLOCK,), tl.float32)
    for k in range(d):
        c = tl.load(coeff_ptr + k)
        s += c * tl.extra.cuda.libdevice.pow(x, k.to(tl.float32))
    tl.store(out_ptr + i.to(tl.int64), s, mask=mask)


def solve(coeffs, x, out, D, N):
    BLOCK = 1024
    poly_pow_kernel[(triton.cdiv(N, BLOCK),)](coeffs, x, out, D, N, BLOCK=BLOCK)
