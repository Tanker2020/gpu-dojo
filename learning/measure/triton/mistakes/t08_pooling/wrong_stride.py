# T08 mistake: a stride of 2 inside the block.
#
# The lanes are numbered 0, 2, 4, ... so each program writes every other element and
# leaves the rest of its range untouched.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) * 2
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    left1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=0.0)
    left2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=0.0)
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


def pool3(out, a, n):
    BLOCK_SIZE = 1024
    pool3_kernel[(triton.cdiv(n, BLOCK_SIZE),)](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
