# Puzzle T02 - Zip (naive version: one element per program)
#
# Correct, but every program handles a single element, so the GPU launches one program per element.
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(out_ptr, a_ptr, b_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offsets)
    b = tl.load(b_ptr + offsets)
    tl.store(out_ptr + offsets, a + b)


def vector_add(out, a, b, n):
    BLOCK_SIZE = 1
    grid = (n // BLOCK_SIZE,)
    vector_add_kernel[grid](out, a, b, BLOCK_SIZE=BLOCK_SIZE)
