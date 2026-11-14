"""Leaky ReLU: out[i] = x[i] if x[i] > 0 else alpha*x[i].

x and out are float32 CUDA tensors of shape (N,); alpha is a Python float.
N is at most 25,000,000 in the tests; the last block is partial.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(x_ptr, out_ptr, alpha, n, BLOCK: tl.constexpr):
    # TODO: the branch is x > 0 (strict); negative values are multiplied by alpha.
    pass


def solve(x, out, alpha, N):
    BLOCK = 1024
    leaky_relu_kernel[(triton.cdiv(N, BLOCK),)](x, out, alpha, N, BLOCK=BLOCK)
