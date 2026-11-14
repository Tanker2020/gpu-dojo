"""Stable stream compaction.

input is a float32 CUDA tensor of shape (N,); out is a float32 CUDA tensor of
shape (N,) and starts uninitialized; count is an int32 CUDA tensor of shape
(1,). N is a Python int.

Keep, in the original order, every element x with x > 0.0 (so 0.0 and -0.0 are
dropped) and write the kept values to out[0..k). Write k to count[0]. out's
entries from k to N are not compared.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the compaction on the host.
"""
import triton
import triton.language as tl


@triton.jit
def compact_kernel(input_ptr, out_ptr, count_ptr, N, BLOCK: tl.constexpr):
    # TODO: a block needs to know how many elements earlier blocks kept.
    # Compute each block's local prefix and kept count, scan the counts, then
    # scatter the kept values to their global positions (order matters).
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(out_ptr + offs, 1.0, mask=mask)
    tl.store(count_ptr, 0)


def solve(input, out, count, N):
    BLOCK = 1024
    compact_kernel[(triton.cdiv(N, BLOCK),)](input, out, count, N, BLOCK=BLOCK)
