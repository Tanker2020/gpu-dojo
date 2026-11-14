import triton
import triton.language as tl


@triton.jit
def flip_kernel(image_ptr, out_ptr, h, w, c, BW: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BW + tl.arange(0, BW)
    k = tl.arange(0, 4)
    mask = (col[:, None] < w) & (k[None, :] < c)
    src_col = w - 1 - col
    src = (row.to(tl.int64) * w + src_col[:, None].to(tl.int64)) * c + k[None, :].to(tl.int64)
    dst = (row.to(tl.int64) * w + col[:, None].to(tl.int64)) * c + k[None, :].to(tl.int64)
    v = tl.load(image_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + dst, v, mask=mask)


def solve(image, out, H, W, C):
    BW = 128
    flip_kernel[(triton.cdiv(W, BW), H)](image, out, H, W, C, BW=BW)
