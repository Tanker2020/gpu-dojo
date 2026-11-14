# Correct, but BLOCK_SIZE 8 gives each of the 128 threads less than one value.
import triton
import triton.language as tl


@triton.jit
def scale_shift_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2.5 - 1.0, mask=mask)


def scale_shift(out, a, n):
    BLOCK_SIZE = 8
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    scale_shift_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
