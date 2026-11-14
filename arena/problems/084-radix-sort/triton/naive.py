# This naive version is slower because it sorts one bit per pass: the simplest
# stable radix sort needs 32 passes (one per bit) instead of the solution's four
# 8-bit passes, so it re-reads and re-writes the whole 50M-key array 32 times
# and calls the tile histogram/sort kernels 32 times.
import torch
import triton
import triton.language as tl

BLOCK = 1024
LOG_BLOCK = 10
NBINS = 2
SCAN = 1024


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def counts_kernel(src_ptr, counts_ptr, tstart_ptr, N, ntiles, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    key = tl.load(src_ptr + offs, mask=mask, other=0)
    digit = ((key >> shift) & 1).to(tl.int32)
    hist = tl.histogram(digit, 2, mask=mask)
    cum = tl.cumsum(hist, axis=0)
    bins = tl.arange(0, 2)
    row = bins * ntiles + pid
    tl.store(counts_ptr + row, hist, mask=bins < 2)
    tl.store(tstart_ptr + row, cum - hist, mask=bins < 2)


@triton.jit(do_not_specialize=["ntiles"])
def scan_kernel(counts_ptr, pref_ptr, totals_ptr, ntiles, SCAN: tl.constexpr):
    digit = tl.program_id(0)
    base = digit * ntiles
    carry = 0
    for start in range(0, ntiles, SCAN):
        idx = start + tl.arange(0, SCAN)
        mask = idx < ntiles
        cnt = tl.load(counts_ptr + base + idx, mask=mask, other=0)
        tl.store(pref_ptr + base + idx, carry + tl.cumsum(cnt, axis=0) - cnt, mask=mask)
        carry += tl.sum(cnt, axis=0)
    tl.store(totals_ptr + digit, carry, mask=digit < 2)


@triton.jit
def gscan_kernel(totals_ptr, gstart_ptr):
    bins = tl.arange(0, 2)
    mask = bins < 2
    tot = tl.load(totals_ptr + bins, mask=mask, other=0)
    tl.store(gstart_ptr + bins, tl.cumsum(tot, axis=0) - tot, mask=mask)


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def scatter_kernel(src_ptr, dst_ptr, pref_ptr, tstart_ptr, gstart_ptr, N, ntiles, shift,
                   LOG_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    lane = tl.arange(0, BLOCK)
    mask = base + lane < N
    key = tl.load(src_ptr + base + lane, mask=mask, other=0)
    digit = ((key >> shift) & 1).to(tl.int32)
    packed = tl.where(mask, digit * BLOCK + lane, 0x7FFFFFFF)
    order = tl.sort(packed)
    q = tl.arange(0, BLOCK)
    keep = q < (N - base)
    lane_of = order & (BLOCK - 1)
    digit_of = (order >> LOG_BLOCK) & 1
    key = tl.load(src_ptr + base + lane_of, mask=keep, other=0)
    pre = tl.load(pref_ptr + digit_of * ntiles + pid, mask=keep, other=0)
    ts = tl.load(tstart_ptr + digit_of * ntiles + pid, mask=keep, other=0)
    gs = tl.load(gstart_ptr + digit_of, mask=keep, other=0)
    tl.store(dst_ptr + gs + pre + q - ts, key, mask=keep)


def solve(input, output, N):
    ntiles = (N + BLOCK - 1) // BLOCK
    tmp = torch.empty_like(input)
    counts = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    tstart = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    pref = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    totals = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    gstart = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    src = input
    for shift in range(0, 32):
        dst = tmp if (shift & 1) == 0 else output
        counts_kernel[(ntiles,)](src, counts, tstart, N, ntiles, shift, BLOCK=BLOCK)
        scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
        gscan_kernel[(1,)](totals, gstart)
        scatter_kernel[(ntiles,)](src, dst, pref, tstart, gstart, N, ntiles, shift,
                                  LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
        src = dst
