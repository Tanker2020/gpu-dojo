"""SiLU / Swish: out[i] = x[i] * sigmoid(x[i]).

x and out are float32 CUDA tensors of shape (N,). |x| reaches 100; the
output must stay finite. N <= 25,000,000 in tests; mask the tail.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def silu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: x * sigmoid(x), using a stable sigmoid for large negative x.
    pass


def solve(x, out, N):
    BLOCK = 1024
    silu_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
