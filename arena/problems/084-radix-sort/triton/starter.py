"""Least-significant-digit radix sort of unsigned 32-bit keys.

input is uint32 (N,), output is uint32 (N,) and starts uninitialized; input
must not be modified. N is a Python int, 1 <= N <= 50,000,000, and the keys use
the whole 32-bit range. The tests include sorted, reverse-sorted, all-equal,
five-distinct, only-top-byte, only-low-byte and 90%-one-value keys, so no
bucket may have a fixed capacity and every pass must be stable.

Planned four 8-bit passes, four kernels per pass:
  1. counts_kernel: per tile of BLOCK keys, tl.histogram of the 256 digit
     values. counts[d * ntiles + tile] is the tile's count of digit d and
     tstart[d * ntiles + tile] its exclusive digit prefix.
  2. scan_kernel: one program per digit, an exclusive tl.cumsum of the counts
     down the tiles into pref[d * ntiles + tile], plus that digit's total.
  3. gscan_kernel: exclusive scan of the 256 totals into gstart[d].
  4. scatter_kernel: tl.sort of the packed (digit << LOG_BLOCK | lane) pairs
     gives the stable digit order in the tile; a key with digit d at sorted
     position q goes to gstart[d] + pref[d, tile] + q - tstart[d, tile].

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
    # TODO: offs = tile * BLOCK + arange; mask offs < N; digit = (key >> shift) & 255;
    # hist = tl.histogram(digit.to(tl.int32), 256, mask=mask); store hist at
    # counts_ptr + digit * ntiles + tile and tl.cumsum(hist) - hist at
    # tstart_ptr + digit * ntiles + tile.
    pass


@triton.jit(do_not_specialize=["ntiles"])
def scan_kernel(counts_ptr, pref_ptr, totals_ptr, ntiles, SCAN: tl.constexpr):
    # TODO: one program per digit; carry = 0; loop over the tiles in SCAN
    # chunks: store the exclusive tl.cumsum of the counts plus carry into pref,
    # then carry += tl.sum(chunk); finally store carry as the digit's total.
    pass


@triton.jit
def gscan_kernel(totals_ptr, gstart_ptr):
    # TODO: load the 256 totals, store their exclusive cumsum into gstart.
    pass


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def scatter_kernel(src_ptr, dst_ptr, pref_ptr, tstart_ptr, gstart_ptr, N, ntiles, shift,
                   LOG_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: pack (digit << LOG_BLOCK | lane), tl.sort it, reload each key by
    # its lane, and store it at gstart[d] + pref[d, tile] + q - tstart[d, tile].
    pass


def solve(input, output, N):
    ntiles = (N + BLOCK - 1) // BLOCK
    tmp = torch.empty_like(input)
    counts = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    tstart = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    pref = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    totals = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    gstart = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    # TODO: four passes, the destination alternates tmp, output, tmp, output.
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
