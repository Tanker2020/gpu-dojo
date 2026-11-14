"""Inclusive prefix sum: output[i] = sum_{j<=i} input[j].

input and output are float32 CUDA tensors of N elements; N <= 40,000,000 in
tests. tl.cumsum only works within one program, so block totals need a scan
and a second pass adds the block offsets. Use 64-bit offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def block_scan_kernel(input_ptr, out_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    # TODO: each program scans one block with tl.cumsum, stores it, and stores
    # the block total for the offsets pass.
    pass


def solve(inp, output, N):
    # TODO: block scans, exclusive scan of the block totals, then add offsets.
    pass
