# T08 mistake: the missing terms load 1.0, not 0.0.
#
# At i = 0 both shifted loads are masked and return 1.0 each, so out[0] is a[0] + 2.
# At i = 1 one term is masked, so out[1] is a[1] + a[0] + 1.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    left1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=1.0)
    left2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=1.0)
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


def pool3(out, a, n):
    BLOCK_SIZE = 1024
    pool3_kernel[(triton.cdiv(n, BLOCK_SIZE),)](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
