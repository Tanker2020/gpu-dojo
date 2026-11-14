import triton
import triton.language as tl


@triton.jit
def invert_kernel(image_ptr, n_pixels, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, 4)
    mask = (p[:, None] < n_pixels) & (ch[None, :] < 4)
    offs = p[:, None].to(tl.int64) * 4 + ch[None, :].to(tl.int64)
    v = tl.load(image_ptr + offs, mask=mask, other=0)
    out = tl.where(ch[None, :] == 3, v, 255 - v)
    tl.store(image_ptr + offs, out, mask=mask)


def solve(image, H, W):
    BLOCK = 256
    invert_kernel[(triton.cdiv(H * W, BLOCK),)](image, H * W, BLOCK=BLOCK)
