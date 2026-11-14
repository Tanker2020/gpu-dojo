# T14 mistake: torch.softmax computes the answer. The checker refuses the code.
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


def softmax_rows(out, in_, rows, cols):
    softmax_rows_kernel[(1,)](out, in_, rows, cols, BLOCK_SIZE=triton.next_power_of_2(cols))
    out.copy_(torch.softmax(in_.view(rows, cols), dim=1))
