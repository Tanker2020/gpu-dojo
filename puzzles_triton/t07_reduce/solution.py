# Puzzle T07 - Reductions (reference solution)
#
# One program per row. BLOCK_SIZE is the next power of two above n_cols, so the row
# fits in one block. Every lane past the row loads 0.0, the identity of addition, and
# tl.sum builds the reduction tree for the whole block.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                                  # one program per row
    cols = tl.arange(0, BLOCK_SIZE)                         # one lane per column
    mask = cols < n_cols                                    # False past the end of the row
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)                                # one value for the whole block
    tl.store(out_ptr + row, total, mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)             # a power of two, row length rounded up
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
