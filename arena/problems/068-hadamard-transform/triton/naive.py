# This naive version is slower because each program owns one row and walks all
# butterflies of a stage with scalar loads; the solution vectorizes the pair
# index across many rows and pairs.
import torch
import triton
import triton.language as tl


@triton.jit
def butterfly_row_kernel(src_ptr, dst_ptr, n, h):
    row = tl.program_id(0)
    for group in range(0, n, 2 * h):
        for off in range(0, h):
            base = row.to(tl.int64) * n + group + off
            a = tl.load(src_ptr + base)
            b = tl.load(src_ptr + base + h)
            tl.store(dst_ptr + base, a + b)
            tl.store(dst_ptr + base + h, a - b)


@triton.jit
def copy_kernel(src_ptr, dst_ptr, total, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    tl.store(dst_ptr + i.to(tl.int64), tl.load(src_ptr + i.to(tl.int64), mask=mask), mask=mask)


def solve(x, y, M, n):
    total = M * n
    if n == 1:
        copy_kernel[(triton.cdiv(total, 1024),)](x, y, total, BLOCK=1024)
        return
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    src = x
    use_b = False
    h = 1
    while h < n:
        dst = b if use_b else a
        butterfly_row_kernel[(M,)](src, dst, n, h)
        src = dst
        use_b = not use_b
        h *= 2
    copy_kernel[(triton.cdiv(total, 1024),)](src, y, total, BLOCK=1024)
