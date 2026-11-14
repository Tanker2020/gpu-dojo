# Puzzle T04 - 2D map
#
# Add 10 to every element of a row-major matrix: out[i, j] = a[i, j] + 10.
# A 2D grid of programs covers the matrix: tl.program_id(0) counts blocks of columns and
# tl.program_id(1) counts blocks of rows. The matrix sides are NOT multiples of the block.
import triton
import triton.language as tl


@triton.jit
def add_ten_2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    # FILL ME IN (roughly 6 lines): column offsets, row offsets, 2D offset, 2D mask, load, store
    pass


def add_ten_2d(out, a, n_rows, n_cols):
    # FILL ME IN (roughly 4 lines): choose BLOCK_X and BLOCK_Y, compute the 2D grid, launch the kernel
    pass
