"""Sort single-precision floats, ascending, keeping every bit pattern.

input is float32 (N,), output is float32 (N,) and starts uninitialized; input
must not be modified. N is a Python int, 1 <= N <= 33,554,432. Values are
finite or +-inf (never NaN); denormals and both zeros occur, and the tests
include all-negative, many-zero, extreme-value, sorted and reverse-sorted
inputs.

Planned: map each float bit pattern u to the order-preserving uint32 key
    key = (u >> 31) ? ~u : (u | 0x80000000)
then run the four-pass LSD radix sort from problem 84 (per tile tl.histogram,
per-digit scans over the tiles, tl.sort of the packed (digit, lane) pairs) and
undo the map while storing the last pass. The map is a bijection, so -0.0 and
+0.0 both survive (-0.0 sorts just below +0.0). Pass 0 reads the floats and
transforms while counting; passes 1-3 read the uint32 keys.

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


@triton.jit
def to_key(u):
    # TODO: negative floats (sign bit set) flip every bit, the rest flip the sign bit.
    return u


@triton.jit
def from_key(k):
    # TODO: invert to_key.
    return k


@triton.jit(do_not_specialize=["N", "ntiles"])
def transform_counts_kernel(src_ptr, keys_ptr, counts_ptr, tstart_ptr, N, ntiles,
                            BLOCK: tl.constexpr):
    # TODO: load float bits, map them with to_key, store the keys, then count
    # the 256 low-byte digits with tl.histogram and store the counts and this
    # tile's exclusive digit prefix.
    pass


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def counts_kernel(src_ptr, counts_ptr, tstart_ptr, N, ntiles, shift, BLOCK: tl.constexpr):
    # TODO: like transform_counts_kernel but the source already holds uint32 keys.
    pass


@triton.jit(do_not_specialize=["ntiles"])
def scan_kernel(counts_ptr, pref_ptr, totals_ptr, ntiles, SCAN: tl.constexpr):
    # TODO: one program per digit: exclusive tl.cumsum of the counts down the
    # tiles into pref, and store the digit total.
    pass


@triton.jit
def gscan_kernel(totals_ptr, gstart_ptr):
    # TODO: exclusive cumsum of the 256 digit totals into gstart.
    pass


@triton.jit(do_not_specialize=["N", "ntiles", "shift"])
def scatter_kernel(src_ptr, dst_ptr, pref_ptr, tstart_ptr, gstart_ptr, N, ntiles, shift,
                   INV: tl.constexpr, LOG_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: pack (digit << LOG_BLOCK | lane), tl.sort it, reload each key by
    # its lane, position it at gstart[d] + pref[d, tile] + q - tstart[d, tile]
    # and, on the last pass (INV), store from_key(key) bitcast to float.
    pass


def solve(input, output, N):
    ntiles = (N + BLOCK - 1) // BLOCK
    keys1 = torch.empty((N,), device=input.device, dtype=torch.uint32)
    keys2 = torch.empty((N,), device=input.device, dtype=torch.uint32)
    counts = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    tstart = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    pref = torch.empty((NBINS * ntiles,), device=input.device, dtype=torch.int32)
    totals = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    gstart = torch.empty((NBINS,), device=input.device, dtype=torch.int32)
    # TODO: four passes (shifts 0, 8, 16, 24); the last one writes `output`.
    transform_counts_kernel[(ntiles,)](input, keys1, counts, tstart, N, ntiles, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](keys1, keys2, pref, tstart, gstart, N, ntiles, 0,
                              INV=False, LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](keys2, counts, tstart, N, ntiles, 8, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](keys2, keys1, pref, tstart, gstart, N, ntiles, 8,
                              INV=False, LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](keys1, counts, tstart, N, ntiles, 16, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](keys1, keys2, pref, tstart, gstart, N, ntiles, 16,
                              INV=False, LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
    counts_kernel[(ntiles,)](keys2, counts, tstart, N, ntiles, 24, BLOCK=BLOCK)
    scan_kernel[(NBINS,)](counts, pref, totals, ntiles, SCAN=SCAN)
    gscan_kernel[(1,)](totals, gstart)
    scatter_kernel[(ntiles,)](keys2, output, pref, tstart, gstart, N, ntiles, 24,
                              INV=True, LOG_BLOCK=LOG_BLOCK, BLOCK=BLOCK)
