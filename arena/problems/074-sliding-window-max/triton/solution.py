"""Sliding-window maximum.

x is float32 (N,), out is float32 (N-W+1) and starts uninitialized. N and W
are Python ints with 1 <= W <= min(N, 4096), 1 <= N <= 100,000,000; values are
finite and may all be negative. out[i] = max(x[i..i+W-1]) and is compared
exactly.

The solution builds a sparse table of power-of-two maxima. With k =
floor(log2 W) and span = 2^k, the window [i, i+W-1] is covered by the two
overlapping spans [i, i+span-1] and [i+W-span, i+W-1], so only k doubling
passes over global memory are needed. Each pass is vectorized and independent
of W; the alternative of loading all W values per output costs O(N*W).

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the maxima on the host.
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def level_kernel(src_ptr, dst_ptr, N, shift, BLOCK: tl.constexpr):
    # dst[i] = max(src[i], src[i + shift]); it covers 2*shift positions.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i + shift < N
    a = tl.load(src_ptr + i.to(tl.int64), mask=mask, other=-float("inf"))
    b = tl.load(src_ptr + (i + shift).to(tl.int64), mask=mask, other=-float("inf"))
    tl.store(dst_ptr + i.to(tl.int64), tl.maximum(a, b), mask=mask)


@triton.jit
def finish_kernel(src_ptr, out_ptr, M, offset, BLOCK: tl.constexpr):
    # The two overlapping spans of length 2^k together cover the whole window.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < M
    a = tl.load(src_ptr + i.to(tl.int64), mask=mask, other=-float("inf"))
    b = tl.load(src_ptr + (i + offset).to(tl.int64), mask=mask, other=-float("inf"))
    tl.store(out_ptr + i.to(tl.int64), tl.maximum(a, b), mask=mask)


@triton.jit
def copy_kernel(src_ptr, out_ptr, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < M
    tl.store(out_ptr + i.to(tl.int64),
             tl.load(src_ptr + i.to(tl.int64), mask=mask, other=0.0), mask=mask)


def solve(x, out, N, W):
    M = N - W + 1
    if W == 1:
        BLOCK = 1024
        copy_kernel[(triton.cdiv(M, BLOCK),)](x, out, M, BLOCK=BLOCK)
        return
    # span = 2^k is the largest power of two not above W.
    k = int(math.log2(W))
    span = 1 << k
    BLOCK = 1024
    nb = triton.cdiv(N, BLOCK)
    buf_a = torch.empty_like(x)
    buf_b = torch.empty_like(x)
    prev = x
    for j in range(1, k + 1):
        dst = buf_a if (j & 1) else buf_b
        level_kernel[(nb,)](prev, dst, N, 1 << (j - 1), BLOCK=BLOCK)
        prev = dst
    finish_kernel[(triton.cdiv(M, BLOCK),)](prev, out, M, W - span, BLOCK=BLOCK)
