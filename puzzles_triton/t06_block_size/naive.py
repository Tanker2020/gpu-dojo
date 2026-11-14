# Puzzle T06 - Block size (naive version: BLOCK_SIZE 32)
#
# Correct, but each program has only 32 values for 128 threads, so three quarters of the lanes
# do nothing and the GPU starts many more programs. BLOCK_SIZE 1024 is about 1.4 times faster.
import triton
import triton.language as tl


@triton.jit
def scale_shift_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2.5 - 1.0, mask=mask)


def scale_shift(out, a, n):
    BLOCK_SIZE = 32
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    scale_shift_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
