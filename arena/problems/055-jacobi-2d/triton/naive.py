# This naive version is slower because one program owns one row and walks it
# with scalar loads, so only H programs exist and neighbours are read one
# element at a time. It still launches one kernel per iteration.
import triton
import triton.language as tl


@triton.jit
def jacobi_row_kernel(src_ptr, dst_ptr, h, w):
    y = tl.program_id(0)
    for x in range(0, w):
        idx = y.to(tl.int64) * w + x
        v = tl.load(src_ptr + idx)
        if x == 0 or x + 1 == w or y == 0 or y + 1 == h:
            tl.store(dst_ptr + idx, v)
        else:
            avg = 0.25 * (tl.load(src_ptr + idx - 1) + tl.load(src_ptr + idx + 1)
                          + tl.load(src_ptr + idx - w) + tl.load(src_ptr + idx + w))
            tl.store(dst_ptr + idx, avg)


@triton.jit
def copy_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    tl.store(dst_ptr + idx.to(tl.int64), tl.load(src_ptr + idx.to(tl.int64), mask=mask), mask=mask)


def solve(inp, out, H, W, T):
    import torch
    tmp = torch.empty_like(inp)
    a, b = inp, tmp
    for _ in range(T):
        jacobi_row_kernel[(H,)](a, b, H, W)
        a, b = b, a
    copy_kernel[(triton.cdiv(H * W, 1024),)](a, out, H * W, BLOCK=1024)
