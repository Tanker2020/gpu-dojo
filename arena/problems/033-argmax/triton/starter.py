"""Argmax: output[0] is the index of the largest value.

input is a float32 CUDA tensor of N elements; output is one int32 and starts
uninitialized. Ties return the smallest index; -0.0 and +0.0 compare equal.
N <= 40,000,000 in tests. Use a multi-block reduction with a left tie-break.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def argmax_partial_kernel(input_ptr, pmax_ptr, pidx_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: each program finds the best (value, leftmost index) in its chunk and
    # stores the pair; keep index ties to the left.
    pass


def solve(inp, output, N):
    # TODO: allocate partial maxima/indices, launch the partial kernel, then
    # reduce them with the same left tie-break.
    pass
