# This naive version is slower because it scans every row and every column with
# a scalar sequential loop instead of tl.cumsum and vectorized column chunks.
import triton
import triton.language as tl


@triton.jit
def row_scan_naive_kernel(in_ptr, out_ptr, w):
    row = tl.program_id(0)
    acc = 0.0
    for x in range(0, w):
        acc += tl.load(in_ptr + row.to(tl.int64) * w + x)
        tl.store(out_ptr + row.to(tl.int64) * w + x, acc)


@triton.jit
def col_scan_naive_kernel(out_ptr, h, w):
    col = tl.program_id(0)
    acc = 0.0
    for y in range(0, h):
        acc += tl.load(out_ptr + y.to(tl.int64) * w + col)
        tl.store(out_ptr + y.to(tl.int64) * w + col, acc)


def solve(inp, out, H, W):
    row_scan_naive_kernel[(H,)](inp, out, W)
    col_scan_naive_kernel[(W,)](out, H, W)
