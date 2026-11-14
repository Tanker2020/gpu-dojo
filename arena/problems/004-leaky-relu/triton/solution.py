import triton
import triton.language as tl


@triton.jit
def leaky_relu_kernel(x_ptr, out_ptr, alpha, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.where(x > 0.0, x, alpha * x), mask=mask)


def solve(x, out, alpha, N):
    BLOCK = 1024
    leaky_relu_kernel[(triton.cdiv(N, BLOCK),)](x, out, alpha, N, BLOCK=BLOCK)
