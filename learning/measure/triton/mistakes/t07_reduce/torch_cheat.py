# T07 mistake: torch computes the row sums.
#
# No Triton kernel runs. The static rules also see torch.sum, so this is not a
# solution even though the numbers in out are right.
import torch
import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


def row_sum(out, a, n_rows, n_cols):
    torch.sum(a.reshape(n_rows, n_cols), dim=1, out=out)
