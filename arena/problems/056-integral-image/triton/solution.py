import triton
import triton.language as tl


@triton.jit
def row_scan_kernel(in_ptr, out_ptr, w, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    carry = 0.0
    for base in range(0, w, BLOCK):
        x = base + tl.arange(0, BLOCK)
        mask = x < w
        v = tl.load(in_ptr + row.to(tl.int64) * w + x, mask=mask, other=0.0)
        c = tl.cumsum(v, axis=0) + carry
        tl.store(out_ptr + row.to(tl.int64) * w + x, c, mask=mask)
        carry += tl.sum(v, axis=0)


@triton.jit
def col_scan_kernel(out_ptr, h, w, BC: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    mask = cols < w
    acc = tl.zeros((BC,), tl.float32)
    for row in range(0, h):
        v = tl.load(out_ptr + row.to(tl.int64) * w + cols, mask=mask, other=0.0)
        acc += v
        tl.store(out_ptr + row.to(tl.int64) * w + cols, acc, mask=mask)


def solve(inp, out, H, W):
    BLOCK, BC = 1024, 64
    row_scan_kernel[(H,)](inp, out, W, BLOCK=BLOCK)
    col_scan_kernel[(triton.cdiv(W, BC),)](out, H, W, BC=BC)
