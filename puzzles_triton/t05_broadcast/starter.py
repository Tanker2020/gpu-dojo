# Puzzle T05 - Broadcast
#
# Combine a row vector and a column vector into a matrix: out[i, j] = a[j] + b[i].
# a has n_cols values and b has n_rows values; out is a row-major n_rows x n_cols matrix.
# The matrix sides are NOT multiples of the block.
import triton
import triton.language as tl


@triton.jit
def broadcast_add_kernel(out_ptr, a_ptr, b_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    # FILL ME IN (roughly 7 lines): load the row vector a and the column vector b,
    # give each one a second dimension, add them, store the 2D block
    pass


def broadcast_add(out, a, b, n_rows, n_cols):
    # FILL ME IN (roughly 4 lines): choose BLOCK_X and BLOCK_Y, compute the 2D grid, launch the kernel
    pass
