# Puzzle T10 - Dot on a tile
#
# One program multiplies a whole small matrix: C (M x N) = A (M x K) @ B (K x N).
# M, N and K are fixed for each test and at most 64. tl.dot needs M and N at
# least 1 and K at least 8, and each block side comes from triton.next_power_of_2.
# The answer must be full float32: tl.dot's default for float32 inputs is TF32.
import triton
import triton.language as tl


@triton.jit
def tile_dot_kernel(out_ptr, a_ptr, b_ptr, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # FILL ME IN (roughly 11 lines): the one program id, the row, column and K
    # vectors, two masked loads with other=0.0, tl.dot with input_precision="ieee",
    # and a masked store
    pass


def tile_dot(out, a, b, M, N, K):
    # FILL ME IN (roughly 5 lines): one block size per side, rounded up to a power
    # of two, then one program
    pass
