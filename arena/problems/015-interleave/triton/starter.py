"""Interleave: out[2i] = a[i], out[2i+1] = b[i].

a, b and out are float32 CUDA tensors; a and b have N elements, out has 2N.
N is at most 25,000,000 in the tests; exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def interleave_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK indices; store a[i] at 2i and b[i] at 2i+1.
    pass


def solve(a, b, out, N):
    BLOCK = 1024
    interleave_kernel[(triton.cdiv(N, BLOCK),)](a, b, out, N, BLOCK=BLOCK)
