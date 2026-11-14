import triton
import triton.language as tl


@triton.jit
def gray_kernel(rgb_ptr, gray_ptr, n_pixels, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = p < n_pixels
    p64 = p.to(tl.int64)
    r = tl.load(rgb_ptr + 3 * p64, mask=mask)
    g = tl.load(rgb_ptr + 3 * p64 + 1, mask=mask)
    b = tl.load(rgb_ptr + 3 * p64 + 2, mask=mask)
    tl.store(gray_ptr + p64, 0.299 * r + 0.587 * g + 0.114 * b, mask=mask)


def solve(rgb, gray, H, W):
    BLOCK = 1024
    gray_kernel[(triton.cdiv(H * W, BLOCK),)](rgb, gray, H * W, BLOCK=BLOCK)
