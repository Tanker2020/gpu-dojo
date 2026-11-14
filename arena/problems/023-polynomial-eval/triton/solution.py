import triton
import triton.language as tl


@triton.jit
def poly_kernel(coeff_ptr, x_ptr, out_ptr, d, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(x_ptr + i.to(tl.int64), mask=mask)
    r = tl.zeros((BLOCK,), tl.float32) + tl.load(coeff_ptr + d - 1)
    for t in range(d - 1):
        k = d - 2 - t
        r = r * x + tl.load(coeff_ptr + k)
    tl.store(out_ptr + i.to(tl.int64), r, mask=mask)


def solve(coeffs, x, out, D, N):
    BLOCK = 1024
    poly_kernel[(triton.cdiv(N, BLOCK),)](coeffs, x, out, D, N, BLOCK=BLOCK)
