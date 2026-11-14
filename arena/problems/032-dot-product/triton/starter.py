"""Dot product: output[0] = sum_i A[i] * B[i].

A and B are float32 CUDA tensors of N elements; output is one float and starts
uninitialized. N <= 40,000,000 in tests. A multi-block reduction is needed.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def dot_partial_kernel(a_ptr, b_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: each program accumulates one chunk of A*B and stores its partial sum.
    pass


def solve(A, B, output, N):
    # TODO: allocate the partials, launch dot_partial_kernel, then reduce them.
    pass
