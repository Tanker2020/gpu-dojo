"""Reverse an array in place.

data is a float32 CUDA tensor of shape (N,) and is both input and output.
N is at most 25,000,000 in the tests. Each pair (i, N-1-i) is swapped once;
read both ends before either store. Odd N leaves the middle element alone.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def reverse_kernel(data_ptr, n, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK pairs. For i < N-1-i, load both elements
    # first, then store them swapped. Do not touch the middle element of odd N.
    pass


def solve(data, N):
    BLOCK = 512
    reverse_kernel[(triton.cdiv(N, 2 * BLOCK),)](data, N, BLOCK=BLOCK)
