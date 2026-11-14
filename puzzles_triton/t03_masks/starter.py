# Puzzle T03 - Masks
#
# Add 10 to every element of `a`, for ANY number of elements n, not only a multiple of the block.
# You write the kernel and the launch function. The harness calls add_ten_masked(out, a, n).
# The last program has lanes past the end of the array: they must not read or write there.
import triton
import triton.language as tl


@triton.jit
def add_ten_masked_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 5 lines)
    pass


def add_ten_masked(out, a, n):
    # FILL ME IN (roughly 3 lines): the grid must cover all n elements, rounding up
    pass
