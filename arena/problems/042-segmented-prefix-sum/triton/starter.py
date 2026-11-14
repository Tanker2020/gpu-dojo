"""Segmented inclusive prefix sum.

values is a float32 CUDA tensor of shape (N,); flags is a uint8 CUDA tensor of
shape (N,); output is a float32 CUDA tensor of shape (N,) and starts
uninitialized. N is a Python int.

A segment starts at index 0 and at every element whose flag is non-zero.
output[i] is the sum of values from the start of i's segment through i. One
segment can span the whole array, so a per-block scan alone is not enough.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the scan on the host.
"""
import triton
import triton.language as tl


@triton.jit
def segmented_scan_kernel(values_ptr, flags_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # TODO: a segment does not restart at a block boundary. Either scan the
    # whole array in one program, or compute per-block local scans, scan the
    # block summaries, and add the incoming carry to the elements before the
    # first head of each block.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(out_ptr + offs, 0.0, mask=mask)


def solve(values, flags, output, N):
    BLOCK = 1024
    segmented_scan_kernel[(triton.cdiv(N, BLOCK),)](values, flags, output, N, BLOCK=BLOCK)
