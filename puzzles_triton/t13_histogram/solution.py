# Puzzle T13 - Histogram (reference solution: a private count per program)
#
# Each program loads BLOCK_SIZE bytes and compares them with all 256 bin numbers.
# The comparison gives a BLOCK_SIZE x 256 tile of 0s and 1s, and a sum down its
# columns gives this program's count for every bin. One tl.atomic_add per bin then
# merges those 256 counts into bins, so the global atomics no longer depend on the
# input: uniform and skewed bytes take the same time. The block of 256 is the
# fastest of 64, 128 and 256 measured in the lesson.
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    all_bins = tl.arange(0, 256)
    onehot = ((values[:, None] == all_bins[None, :]) & mask[:, None]).to(tl.int32)
    counts = tl.sum(onehot, axis=0)
    tl.atomic_add(bins_ptr + all_bins, counts)


def histogram(bins, data, size):
    BLOCK_SIZE = 256
    grid = (triton.cdiv(size, BLOCK_SIZE),)
    histogram_kernel[grid](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)
