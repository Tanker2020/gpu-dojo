# Puzzle T13 - Histogram (naive version: one tl.atomic_add per byte)
#
# Correct, but every lane adds 1 to its byte's bin in global memory, so the atomics
# wait on each other. A skewed input makes that much worse: when nine of ten bytes
# are 77, almost every lane reaches the same counter. The measured cost of that
# waiting, and the private count that removes it, are in the lesson's chart.
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    tl.atomic_add(bins_ptr + values, 1, mask=mask)


def histogram(bins, data, size):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(size, BLOCK_SIZE),)
    histogram_kernel[grid](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)
