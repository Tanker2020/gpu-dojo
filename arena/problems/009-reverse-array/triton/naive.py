# This naive version is slower because it is out of place: it writes the whole
# reversed array to a scratch buffer and then copies the buffer back, so every
# element travels through memory twice as many times as the in-place swap.
import torch
import triton
import triton.language as tl


@triton.jit
def reverse_copy_kernel(data_ptr, tmp_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(data_ptr + i, mask=mask)
    tl.store(tmp_ptr + (n - 1 - i), v, mask=mask)


@triton.jit
def copy_back_kernel(tmp_ptr, data_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(tmp_ptr + i, mask=mask)
    tl.store(data_ptr + i, v, mask=mask)


def solve(data, N):
    BLOCK = 1024
    tmp = torch.empty_like(data)
    grid = (triton.cdiv(N, BLOCK),)
    reverse_copy_kernel[grid](data, tmp, N, BLOCK=BLOCK)
    copy_back_kernel[grid](tmp, data, N, BLOCK=BLOCK)
