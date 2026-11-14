import triton
import triton.language as tl


@triton.jit
def butterfly_kernel(src_ptr, dst_ptr, total_pairs, n, h):
    p = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = p < total_pairs
    half = n // 2
    row = p // half
    local = p % half
    group = local // h
    off = local % h
    i = group * 2 * h + off
    base = row.to(tl.int64) * n + i
    a = tl.load(src_ptr + base, mask=mask, other=0.0)
    b = tl.load(src_ptr + base + h, mask=mask, other=0.0)
    tl.store(dst_ptr + base, a + b, mask=mask)
    tl.store(dst_ptr + base + h, a - b, mask=mask)


@triton.jit
def copy_kernel(src_ptr, dst_ptr, total, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    tl.store(dst_ptr + i.to(tl.int64), tl.load(src_ptr + i.to(tl.int64), mask=mask), mask=mask)


def solve(x, y, M, n):
    import torch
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
        butterfly_kernel[(triton.cdiv(M * (n // 2), 1024),)](src, dst, M * (n // 2), n, h)
        src = dst
        use_b = not use_b
        h *= 2
    copy_kernel[(triton.cdiv(total, 1024),)](src, y, total, BLOCK=1024)
