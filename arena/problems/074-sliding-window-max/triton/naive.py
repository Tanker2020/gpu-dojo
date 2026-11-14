# This naive version is slower because one program owns one L-sized block and
# builds both local scans with scalar loops over L, writing every element
# twice through global memory. The solution instead runs log2(W) vectorized
# doubling passes over coalesced 1024-element tiles, so it has far more
# parallel work.
import torch
import triton
import triton.language as tl


@triton.jit
def prefix_kernel(x_ptr, pre_ptr, n, w):
    # pre[i] = max(x[block_start .. i]) inside one W-sized block.
    start = tl.program_id(0) * w
    acc = -float("inf")
    for j in range(0, w):
        idx = start + j
        if idx < n:
            acc = tl.maximum(acc, tl.load(x_ptr + idx))
            tl.store(pre_ptr + idx, acc)


@triton.jit
def suffix_kernel(x_ptr, suf_ptr, n, w):
    # suf[i] = max(x[i .. block_end]) inside one W-sized block.
    start = tl.program_id(0) * w
    acc = -float("inf")
    for j in range(0, w):
        idx = start + (w - 1 - j)
        if idx < n:
            acc = tl.maximum(acc, tl.load(x_ptr + idx))
            tl.store(suf_ptr + idx, acc)


@triton.jit
def combine_kernel(suf_ptr, pre_ptr, out_ptr, m, w, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < m
    a = tl.load(suf_ptr + i, mask=mask, other=-float("inf"))
    b = tl.load(pre_ptr + i + w - 1, mask=mask, other=-float("inf"))
    tl.store(out_ptr + i, tl.maximum(a, b), mask=mask)


def solve(x, out, N, W):
    M = N - W + 1
    pre = torch.empty_like(x)
    suf = torch.empty_like(x)
    nb = triton.cdiv(N, W)
    prefix_kernel[(nb,)](x, pre, N, W)
    suffix_kernel[(nb,)](x, suf, N, W)
    BLOCK = 1024
    combine_kernel[(triton.cdiv(M, BLOCK),)](suf, pre, out, M, W, BLOCK=BLOCK)
