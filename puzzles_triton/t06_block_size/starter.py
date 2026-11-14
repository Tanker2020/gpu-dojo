# Puzzle T06 - Block size
#
# Compute out[i] = a[i] * 2.5 - 1.0 for any number of elements n.
# The kernel is the same shape as T03. What is new is that you choose BLOCK_SIZE, and the
# choice changes the time: the lesson has a measured curve for this exact kernel.
import triton
import triton.language as tl


@triton.jit
def scale_shift_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    # FILL ME IN (roughly 5 lines)
    pass


def scale_shift(out, a, n):
    # FILL ME IN: choose BLOCK_SIZE from the measured curve, compute the grid, launch the kernel
    pass
