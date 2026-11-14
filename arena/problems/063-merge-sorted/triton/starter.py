"""Merge two sorted arrays.

A and B are sorted float32 arrays of n and m elements; out has n+m and starts
uninitialized. Either input may be empty, and duplicates must keep A before B.
n+m <= 40,000,000; exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def merge_kernel(a_ptr, b_ptr, out_ptr, n, m, BLOCK: tl.constexpr):
    # TODO: each lane finds its output rank by binary-searching the merge
    # diagonal, then takes A[i-1] or B[j-1] with A winning ties.
    pass


def solve(A, B, out, n, m):
    BLOCK = 512
    merge_kernel[(triton.cdiv(n + m, BLOCK),)](A, B, out, n, m, BLOCK=BLOCK)
