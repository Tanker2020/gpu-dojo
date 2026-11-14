# Puzzle T01 - Map
#
# Write a kernel that adds 10 to every element of `a` and stores the result in `out`.
# The harness launches it for you: one program per block of BLOCK_SIZE elements, and the
# number of elements is always a whole number of blocks, so no mask is needed yet.
import triton
import triton.language as tl


@triton.jit
def add_ten_kernel(out_ptr, a_ptr, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 4 lines)
    pass
