"""Gather: out[i] = src[idx[i]].

src has M floats; idx has N int32 values, all in [0, M); out has N floats.
N is at most 25,000,000 in the tests; the result is an exact copy.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def gather_kernel(src_ptr, idx_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: load idx[i] for a masked block, then load src[idx[i]] and store it.
    pass


def solve(src, idx, out, M, N):
    BLOCK = 1024
    gather_kernel[(triton.cdiv(N, BLOCK),)](src, idx, out, N, BLOCK=BLOCK)
