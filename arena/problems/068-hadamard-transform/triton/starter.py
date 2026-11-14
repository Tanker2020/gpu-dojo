"""Unnormalised Walsh-Hadamard transform (natural/Sylvester order).

x is float32 (M, n), y is (M, n) and starts uninitialized; n is a power of two
up to 8192 and M*n <= 100,000,000. Each stage transforms pairs (i, i+h) to
(a+b, a-b); no 1/sqrt(n) scaling.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def butterfly_kernel(src_ptr, dst_ptr, total_pairs, n, h):
    # TODO: one lane owns one butterfly pair (i, i+h) inside each group of 2h.
    pass


def solve(x, y, M, n):
    # TODO: one pass per stage h = 1,2,4,...,n/2, ping-ponging two buffers.
    pass
