# Puzzle T07 - Reductions (naive version: a block-stride loop with 8 lanes)
#
# Correct, but each program walks along its row 8 columns at a time. A quarter of a
# warp does useful work, and the row needs many passes. The measured curve in the
# lesson shows what the small block costs against one load of the whole row.
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    base = row * n_cols
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):              # block-stride loop over the row
        offsets = start + cols
        mask = offsets < n_cols
        acc += tl.load(a_ptr + base + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(acc, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    BLOCK_SIZE = 8
    row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
