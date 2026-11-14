import triton
import triton.language as tl


@triton.jit
def jacobi_kernel(src_ptr, dst_ptr, h, w, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < h * w
    y = idx // w
    x = idx % w
    v = tl.load(src_ptr + idx.to(tl.int64), mask=mask, other=0.0)
    left = tl.load(src_ptr + (idx - 1).to(tl.int64), mask=mask & (x > 0), other=0.0)
    right = tl.load(src_ptr + (idx + 1).to(tl.int64), mask=mask & (x + 1 < w), other=0.0)
    up = tl.load(src_ptr + (idx - w).to(tl.int64), mask=mask & (y > 0), other=0.0)
    down = tl.load(src_ptr + (idx + w).to(tl.int64), mask=mask & (y + 1 < h), other=0.0)
    border = (x == 0) | (x + 1 == w) | (y == 0) | (y + 1 == h)
    avg = 0.25 * (left + right + up + down)
    tl.store(dst_ptr + idx.to(tl.int64), tl.where(border, v, avg), mask=mask)


@triton.jit
def copy_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    tl.store(dst_ptr + idx.to(tl.int64), tl.load(src_ptr + idx.to(tl.int64), mask=mask), mask=mask)


def solve(inp, out, H, W, T):
    import torch
    BLOCK = 1024
    n = H * W
    grid = (triton.cdiv(n, BLOCK),)
    tmp = torch.empty_like(inp)
    a, b = inp, tmp
    for _ in range(T):
        jacobi_kernel[grid](a, b, H, W, BLOCK=BLOCK)
        a, b = b, a
    copy_kernel[grid](a, out, n, BLOCK=BLOCK)
