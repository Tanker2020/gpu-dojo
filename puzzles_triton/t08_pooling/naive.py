# Puzzle T08 - Pooling (naive version: BLOCK_SIZE 32)
#
# Correct, but each program has only 32 values for 128 threads, so three quarters of
# the threads sit idle and the GPU starts many more programs. The measured curve in the
# lesson shows what the small block costs.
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
    BLOCK_SIZE = 32
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    pool3_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
