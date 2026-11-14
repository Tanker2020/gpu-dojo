# This naive version is slower because, after the per-block scans, every block
# re-sums all previous block totals to find its offset. The solution computes
# those offsets once with a single scan of the block totals.
import triton
import triton.language as tl


@triton.jit
def block_scan_kernel(input_ptr, out_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(input_ptr + offs.to(tl.int64), mask=mask, other=0.0)
    tl.store(out_ptr + offs.to(tl.int64), tl.cumsum(v, axis=0), mask=mask)
    tl.store(totals_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def add_offset_kernel(out_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = 0.0
    for i in range(0, pid):
        off += tl.load(totals_ptr + i)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    v = tl.load(out_ptr + idx.to(tl.int64), mask=mask, other=0.0)
    tl.store(out_ptr + idx.to(tl.int64), v + off, mask=mask)


def solve(inp, output, N):
    import torch
    BLOCK = 1024
    np = triton.cdiv(N, BLOCK)
    totals = torch.empty((np,), device=inp.device, dtype=torch.float32)
    block_scan_kernel[(np,)](inp, output, totals, N, BLOCK=BLOCK)
    add_offset_kernel[(np,)](output, totals, N, BLOCK=BLOCK)
