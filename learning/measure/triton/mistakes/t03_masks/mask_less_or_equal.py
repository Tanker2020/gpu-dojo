# Puzzle T03 - Masks (reference solution)
import triton
import triton.language as tl


@triton.jit
def add_ten_masked_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets <= n                      # False for the lanes past the end of the array
    x = tl.load(a_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + 10.0, mask=mask)


def add_ten_masked(out, a, n):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)    # round up: the last program may be only partly full
    add_ten_masked_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
