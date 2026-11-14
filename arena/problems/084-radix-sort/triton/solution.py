"""Least-significant-digit radix sort of unsigned 32-bit keys.

input is uint32 (N,), output is uint32 (N,) and starts uninitialized; input
must not be modified. N is a Python int, 1 <= N <= 50,000,000, and the keys use
the whole 32-bit range. The tests include sorted, reverse-sorted, all-equal,
five-distinct, only-top-byte, only-low-byte and 90%-one-value keys, so no
bucket may have a fixed capacity and every pass must be stable.

Each of the four 8-bit passes is four kernels:
  1. counts_kernel: per tile of BLOCK keys, tl.histogram of the 256 digit
     values. counts[d * ntiles + tile] is the tile's count of digit d and
     tstart[d * ntiles + tile] is the tile's exclusive digit prefix (how many
     of its keys have a smaller digit).
  2. scan_kernel: one program per digit, an exclusive tl.cumsum of the counts
     down the tiles into pref[d * ntiles + tile]: the number of keys with
     digit d in the tiles before `tile`. It also writes that digit's total.
  3. gscan_kernel: turns the 256 totals into gstart[d], the number of keys in
     the whole array whose digit is below d.
  4. scatter_kernel: tl.sort of the packed (digit << LOG_BLOCK | lane) pairs
     puts the tile's keys in stable digit order. A key with digit d at sorted
     position q goes to gstart[d] + pref[d, tile] + q - tstart[d, tile].
After the passes with shifts 0, 8, 16 and 24 the keys are ascending.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch.sort/argsort may compute the answer on the host.
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024
LOG_BLOCK = 10
NBINS = 256
SCAN = 1024


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def counts_kernel(src_ptr, counts_ptr, tstart_ptr, N, ntiles, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    key = tl.load(src_ptr + offs, mask=mask, other=0)
    digit = ((key >> shift) & 255).to(tl.int32)
    hist = tl.histogram(digit, 256, mask=mask)
    cum = tl.cumsum(hist, axis=0)
    bins = tl.arange(0, 256)
    row = bins * ntiles + pid
    tl.store(counts_ptr + row, hist, mask=bins < 256)
    tl.store(tstart_ptr + row, cum - hist, mask=bins < 256)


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
    tl.store(totals_ptr + digit, carry, mask=digit < 256)


@triton.jit
def gscan_kernel(totals_ptr, gstart_ptr):
    bins = tl.arange(0, 256)
    mask = bins < 256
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
    digit = ((key >> shift) & 255).to(tl.int32)
    packed = tl.where(mask, digit * BLOCK + lane, 0x7FFFFFFF)
    order = tl.sort(packed)
    q = tl.arange(0, BLOCK)
    keep = q < (N - base)
    lane_of = order & (BLOCK - 1)
    digit_of = (order >> LOG_BLOCK) & 255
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
    counts_kernel[(ntiles,)](input, counts, tstart, N, ntiles, 0, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](input, tmp, pref, tstart, gstart, N, ntiles, 0,
                              LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](tmp, counts, tstart, N, ntiles, 8, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](tmp, output, pref, tstart, gstart, N, ntiles, 8,
                              LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](output, counts, tstart, N, ntiles, 16, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](output, tmp, pref, tstart, gstart, N, ntiles, 16,
                              LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](tmp, counts, tstart, N, ntiles, 24, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](tmp, output, pref, tstart, gstart, N, ntiles, 24,
                              LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
