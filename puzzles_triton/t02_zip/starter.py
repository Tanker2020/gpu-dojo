# Puzzle T02 - Zip
#
# Add two vectors: out[i] = a[i] + b[i].
# This time you write the kernel AND the function that launches it. The harness calls
# vector_add(out, a, b, n). n is always a multiple of 4096, so no mask is needed yet.
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(out_ptr, a_ptr, b_ptr, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 5 lines)
    pass


def vector_add(out, a, b, n):
    # FILL ME IN (roughly 3 lines): choose BLOCK_SIZE, compute the grid, launch the kernel
    pass
