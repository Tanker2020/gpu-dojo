# T09 mistake: the blocks overlap by one element.
#
# The first program starts at 0, the next at BLOCK_SIZE - 1, and so on. Element 1023
# is scanned in two blocks, the tail of the array is never reached, and every block
# total is wrong.
import torch
import triton
import triton.language as tl


@triton.jit
def scan_blocks_kernel(out_ptr, a_ptr, sums_ptr, n, n_blocks, WRITE_SUMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, tl.cumsum(x, axis=0), mask=mask)
    if WRITE_SUMS:
        tl.store(sums_ptr + pid, tl.sum(x, axis=0), mask=pid < n_blocks)


@triton.jit
def add_offsets_kernel(out_ptr, sums_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(out_ptr + offsets, mask=mask, other=0.0)
    before = tl.load(sums_ptr + pid - 1, mask=pid > 0, other=0.0)
    tl.store(out_ptr + offsets, x + before, mask=mask)


def prefix_sum(out, a, n):
    BLOCK_SIZE = 1024
    n_blocks = triton.cdiv(n, BLOCK_SIZE)
    sums = torch.empty(n_blocks, device=a.device, dtype=torch.float32)
    scanned = torch.empty(n_blocks, device=a.device, dtype=torch.float32)
    scan_blocks_kernel[(n_blocks,)](out, a, sums, n, n_blocks, WRITE_SUMS=True, BLOCK_SIZE=BLOCK_SIZE)
    scan_blocks_kernel[(1,)](scanned, sums, sums, n_blocks, n_blocks, WRITE_SUMS=False, BLOCK_SIZE=BLOCK_SIZE)
    add_offsets_kernel[(n_blocks,)](out, scanned, n, BLOCK_SIZE=BLOCK_SIZE)
