"""Stable stream compaction.

input is a float32 CUDA tensor of shape (N,); out is a float32 CUDA tensor of
shape (N,) and starts uninitialized; count is an int32 CUDA tensor of shape
(1,). N is a Python int.

Keep, in the original order, every element x with x > 0.0 (so 0.0 and -0.0 are
dropped) and write the kept values to out[0..k). Write k to count[0]. out's
entries from k to N are not compared.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the compaction on the host.
"""
# This naive version is slower because it uses 256-element tiles: 4x more
# blocks and 4x more scalar work in the one-program offset pass, with less
# work per tile to amortise the scan and copy setup.
import torch
import triton
import triton.language as tl


@triton.jit
def local_compact(input_ptr, scratch_ptr, cnt_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(input_ptr + offs, mask=mask, other=0.0)
    keep = (x > 0.0) & mask
    pos = tl.cumsum(keep.to(tl.int32), axis=0) - keep.to(tl.int32)
    tl.store(scratch_ptr + pid * BLOCK + pos, x, mask=keep)
    tl.store(cnt_ptr + pid, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def block_offsets(cnt_ptr, off_ptr, count_ptr, NB):
    acc = 0
    for b in range(0, NB):
        c = tl.load(cnt_ptr + b)
        tl.store(off_ptr + b, acc)
        acc += c
    tl.store(count_ptr, acc)


@triton.jit
def copy_compact(scratch_ptr, out_ptr, cnt_ptr, off_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.load(cnt_ptr + pid)
    off = tl.load(off_ptr + pid)
    i = tl.arange(0, BLOCK)
    mask = i < c
    v = tl.load(scratch_ptr + pid * BLOCK + i, mask=mask, other=0.0)
    tl.store(out_ptr + off + i, v, mask=mask)


def solve(input, out, count, N):
    BLOCK = 256
    nb = triton.cdiv(N, BLOCK)
    device = input.device
    scratch = torch.empty((N,), device=device, dtype=torch.float32)
    cnt = torch.empty((nb,), device=device, dtype=torch.int32)
    off = torch.empty((nb,), device=device, dtype=torch.int32)
    local_compact[(nb,)](input, scratch, cnt, N, BLOCK=BLOCK)
    block_offsets[(1,)](cnt, off, count, nb)
    copy_compact[(nb,)](scratch, out, cnt, off, BLOCK=BLOCK)
