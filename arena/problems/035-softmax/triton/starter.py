"""Softmax over a flat array.

input and output are float32 CUDA tensors of N elements; the output starts
uninitialized. N <= 20,000,000 in tests and values reach +/-1000, so subtract
the global maximum before exp. Every output element must be written.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def max_partial_kernel(x_ptr, pmax_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: each program finds the maximum of one chunk and stores it.
    pass


def solve(inp, out, N):
    # TODO: global max, then exp(x-max)/sum with partial sums, then normalize.
    pass
