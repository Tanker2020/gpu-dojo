# Puzzle T08 - Pooling
#
# out[i] = a[i-2] + a[i-1] + a[i], for every i. A term with a negative index counts as 0.
# One program handles BLOCK_SIZE neighbouring outputs and loads the same block three
# times, shifted by 0, 1 and 2 places. The masks keep every load inside the array.
import triton
import triton.language as tl


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 8 lines): build the offsets and the end mask, load the block
    # three times with different shifts and their own masks, add, and store
    pass


def pool3(out, a, n):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, round the grid up, launch the kernel
    pass
