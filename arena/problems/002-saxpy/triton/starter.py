"""SAXPY: out[i] = a*x[i] + y[i].

x, y and out are float32 CUDA tensors of shape (N,); a is a Python float.
N is at most 25,000,000 in the tests; the last block is partial.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def saxpy_kernel(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK consecutive elements. Load x and y with a
    # tail mask, combine them with a, and store every element of out.
    pass


def solve(x, y, out, a, N):
    BLOCK = 1024
    saxpy_kernel[(triton.cdiv(N, BLOCK),)](x, y, out, a, N, BLOCK=BLOCK)
