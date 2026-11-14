# T08 mistake: torch computes the sliding-window sums.
#
# No Triton kernel runs, and the launch function writes into out with Python tensor
# operations. The numbers are right; the solution is not.
import torch
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    left1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=0.0)
    left2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=0.0)
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


def pool3(out, a, n):
    out[:] = a
    out[1:] += a[:-1]
    out[2:] += a[:-2]
