# T08 mistake: the shifted loads use only the end mask.
#
# At i = 0 the address a[i-1] is one element before the array, and at i = 1 it is
# a[i-2]. other=0.0 does nothing for a lane whose mask is true. Those lanes read the
# checker's guard bytes, which are NaN as float32, and the first outputs become NaN.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    left1 = tl.load(a_ptr + i - 1, mask=mask, other=0.0)
    left2 = tl.load(a_ptr + i - 2, mask=mask, other=0.0)
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


def pool3(out, a, n):
    BLOCK_SIZE = 1024
    pool3_kernel[(triton.cdiv(n, BLOCK_SIZE),)](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
