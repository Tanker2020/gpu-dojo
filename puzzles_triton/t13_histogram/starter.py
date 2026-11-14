# Puzzle T13 - Histogram
#
# Count every byte value 0..255 in `data`. `bins` has 256 unsigned ints and is zeroed
# by the test before the launch: add to it.
#
# Build a private count for all 256 bins in this program, then merge it into `bins`.
# Every write to `bins` must be atomic, so a count must never go there with tl.store.
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 5 lines): the program's offsets and mask, one masked load of
    # the bytes, a BLOCK_SIZE x 256 one-hot comparison masked by the same mask, a
    # tl.sum down its columns, and one atomic add of the 256 counts
    pass


def histogram(bins, data, size):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, compute the grid, launch
    pass
