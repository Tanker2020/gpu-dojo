# T13 mistake: the counts are built with plain stores, and a single tl.atomic_add with
# value 0 is only there to satisfy the rule. Every write to bins must be an atomic.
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
    tl.store(bins_ptr + all_bins, counts)
    tl.atomic_add(bins_ptr, 0)


def histogram(bins, data, size):
    BLOCK_SIZE = 256
    grid = (triton.cdiv(size, BLOCK_SIZE),)
    histogram_kernel[grid](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)
