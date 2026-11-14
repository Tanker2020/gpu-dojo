import triton
import triton.language as tl


@triton.jit
def block_scan_kernel(input_ptr, out_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(input_ptr + offs.to(tl.int64), mask=mask, other=0.0)
    local = tl.cumsum(v, axis=0)
    tl.store(out_ptr + offs.to(tl.int64), local, mask=mask)
    tl.store(totals_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def totals_scan_kernel(totals_ptr, offsets_ptr, np):
    acc = 0.0
    for i in range(np):
        t = tl.load(totals_ptr + i)
        tl.store(offsets_ptr + i, acc)
        acc += t


@triton.jit
def add_offsets_kernel(out_ptr, offsets_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = tl.load(offsets_ptr + pid)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    v = tl.load(out_ptr + idx.to(tl.int64), mask=mask, other=0.0)
    tl.store(out_ptr + idx.to(tl.int64), v + off, mask=mask)


def solve(inp, output, N):
    import torch
    BLOCK = 1024
    np = triton.cdiv(N, BLOCK)
    totals = torch.empty((np,), device=inp.device, dtype=torch.float32)
    offsets = torch.empty((np,), device=inp.device, dtype=torch.float32)
    block_scan_kernel[(np,)](inp, output, totals, N, BLOCK=BLOCK)
    totals_scan_kernel[(1,)](totals, offsets, np)
    add_offsets_kernel[(np,)](output, offsets, N, BLOCK=BLOCK)
