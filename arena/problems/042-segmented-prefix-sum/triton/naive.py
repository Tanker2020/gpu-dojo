"""Segmented inclusive prefix sum.

values is a float32 CUDA tensor of shape (N,); flags is a uint8 CUDA tensor of
shape (N,); output is a float32 CUDA tensor of shape (N,) and starts
uninitialized. N is a Python int.

A segment starts at index 0 and at every element whose flag is non-zero.
output[i] is the sum of values from the start of i's segment through i. One
segment can span the whole array, so a per-block scan alone is not enough.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the scan on the host.
"""
# This naive version is slower because it uses 256-element tiles: there are 4x
# more block summaries, the single-program carry pass visits 4x more of them,
# and the per-tile scan has less work to amortise its setup.
import torch
import triton
import triton.language as tl


@triton.jit
def combine(f1, s1, f2, s2):
    return f1 | f2, tl.where(f2, s2, s1 + s2)


@triton.jit
def local_scan(values_ptr, flags_ptr, out_ptr, hf_ptr, hs_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(values_ptr + offs, mask=mask, other=0.0)
    head = (tl.load(flags_ptr + offs, mask=mask, other=0) != 0) | (offs == 0)
    hf, hs = tl.associative_scan((head, v), 0, combine)
    tl.store(out_ptr + offs, hs, mask=mask)
    tl.store(hf_ptr + pid, tl.max(hf.to(tl.int32), axis=0))
    tl.store(hs_ptr + pid, tl.sum(tl.where(tl.arange(0, BLOCK) == BLOCK - 1, hs, 0.0), axis=0))


@triton.jit
def block_carries(hf_ptr, hs_ptr, carry_ptr, NB):
    carry = 0.0
    for b in range(0, NB):
        has_head = tl.load(hf_ptr + b)
        suffix = tl.load(hs_ptr + b)
        tl.store(carry_ptr + b, carry)
        carry = tl.where(has_head != 0, suffix, carry + suffix)


@triton.jit
def apply_carries(flags_ptr, out_ptr, carry_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    head = (tl.load(flags_ptr + offs, mask=mask, other=0) != 0) | (offs == 0)
    seen_head = tl.cumsum(head.to(tl.int32), axis=0) > 0
    carry = tl.load(carry_ptr + pid)
    v = tl.load(out_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.where(seen_head, v, v + carry), mask=mask)


def solve(values, flags, output, N):
    BLOCK = 256
    nb = triton.cdiv(N, BLOCK)
    device = values.device
    hf = torch.empty((nb,), device=device, dtype=torch.int32)
    hs = torch.empty((nb,), device=device, dtype=torch.float32)
    carry = torch.empty((nb,), device=device, dtype=torch.float32)
    local_scan[(nb,)](values, flags, output, hf, hs, N, BLOCK=BLOCK)
    block_carries[(1,)](hf, hs, carry, nb)
    apply_carries[(nb,)](flags, output, carry, N, BLOCK=BLOCK)
