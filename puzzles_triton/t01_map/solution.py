# Puzzle T01 - Map (reference solution)
#
# Each program handles one block of BLOCK_SIZE neighbouring elements. Its position in the grid
# (tl.program_id) says which block; tl.arange says which element inside the block.
import triton
import triton.language as tl


@triton.jit
def add_ten_kernel(out_ptr, a_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # the BLOCK_SIZE element numbers of this program
    x = tl.load(a_ptr + offsets)
    tl.store(out_ptr + offsets, x + 10.0)
