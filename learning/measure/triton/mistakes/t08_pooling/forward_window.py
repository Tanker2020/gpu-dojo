# T08 mistake: the window looks forward.
#
# out[i] = a[i] + a[i+1] + a[i+2] is a different stencil from out[i] = a[i-2] +
# a[i-1] + a[i]. The CUDA puzzle and this one both use the backward window.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    right1 = tl.load(a_ptr + i + 1, mask=mask & (i + 1 < n), other=0.0)
    right2 = tl.load(a_ptr + i + 2, mask=mask & (i + 2 < n), other=0.0)
    tl.store(out_ptr + i, mid + right1 + right2, mask=mask)


def pool3(out, a, n):
    BLOCK_SIZE = 1024
    pool3_kernel[(triton.cdiv(n, BLOCK_SIZE),)](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
