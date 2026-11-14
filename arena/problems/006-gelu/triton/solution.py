import triton
import triton.language as tl


@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    z = 0.7978845608 * (x + 0.044715 * x * x * x)
    # 0.5 * (1 + tanh(z)) == sigmoid(2z), evaluated without overflow.
    tl.store(out_ptr + offs, x * tl.sigmoid(2.0 * z), mask=mask)


def solve(x, out, N):
    BLOCK = 1024
    gelu_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
