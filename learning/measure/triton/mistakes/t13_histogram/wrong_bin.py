# T13 mistake: the bin index is halved, so two neighbouring byte values share a bin
# and half of the 256 counters stay at 0.
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    tl.atomic_add(bins_ptr + (values // 2), 1, mask=mask)


def histogram(bins, data, size):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(size, BLOCK_SIZE),)
    histogram_kernel[grid](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)
