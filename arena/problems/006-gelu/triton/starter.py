"""GELU (tanh approximation): out = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).

x and out are float32 CUDA tensors of shape (N,); sqrt(2/pi) = 0.7978845608.
N <= 25,000,000 in tests; the last block is partial.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: use the tanh approximation (not erf), with the constant 0.7978845608.
    pass


def solve(x, out, N):
    BLOCK = 1024
    gelu_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
