# Puzzle T03 - Masks (naive version: a block of 32 elements per program)
#
# Correct, but each program handles so few elements that the GPU spends much of its time starting programs.
import triton
import triton.language as tl


@triton.jit
def add_ten_masked_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + 10.0, mask=mask)


def add_ten_masked(out, a, n):
    BLOCK_SIZE = 32
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    add_ten_masked_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
