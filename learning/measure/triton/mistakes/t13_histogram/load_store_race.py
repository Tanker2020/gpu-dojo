# T13 mistake: a plain load, add and store instead of tl.atomic_add. Two lanes that
# reach the same bin can read the same old value, so one increment is lost.
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    old = tl.load(bins_ptr + values, mask=mask, other=0)
    tl.store(bins_ptr + values, old + 1, mask=mask)


def histogram(bins, data, size):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(size, BLOCK_SIZE),)
    histogram_kernel[grid](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)
