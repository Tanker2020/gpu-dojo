"""Logistic sigmoid: out[i] = 1 / (1 + exp(-x[i])).

x and out are float32 CUDA tensors of shape (N,). |x| reaches 100, so the
formula must not overflow; the output must be finite. N <= 25,000,000 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: a stable sigmoid (tl.sigmoid, or a branch on the sign). Do not use
    # exp(x)/(1+exp(x)); it overflows for large positive x.
    pass


def solve(x, out, N):
    BLOCK = 1024
    sigmoid_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
