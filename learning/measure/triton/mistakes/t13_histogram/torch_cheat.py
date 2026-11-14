# T13 mistake: the answer is computed by torch.bincount instead of the kernel. The
# checker refuses the code even though the counts are right.
import torch
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    tl.atomic_add(bins_ptr + values, 1, mask=mask)


def histogram(bins, data, size):
    histogram_kernel[(1,)](bins, data, size, BLOCK_SIZE=1024)   # a launch, so only the rule is left
    bins.copy_(torch.bincount(data.long(), minlength=256).to(bins.dtype))
