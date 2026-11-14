# Puzzle T08 - Pooling (reference solution)
#
# out[i] = a[i-2] + a[i-1] + a[i]. One program handles one block of outputs and reads
# three shifted copies of the same block. The shifted loads also read elements that
# belong to the previous program; the mask on each load goes only as far as the array.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n                                                  # the extra lanes of the last program
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)                # a[i]
    left1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=0.0)   # a[i-1], missing at i = 0
    left2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=0.0)   # a[i-2], missing at i = 0, 1
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


def pool3(out, a, n):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    pool3_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
