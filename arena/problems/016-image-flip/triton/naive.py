# This naive version is slower because it works one output BYTE at a time:
# every element decodes (pixel, channel, row, column) with integer division and
# modulo, then reads one mirrored byte. The solution copies C bytes per pixel
# and keeps the C channel lanes together.
import triton
import triton.language as tl


@triton.jit
def flip_bytes_kernel(image_ptr, out_ptr, h, w, c, total, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    i64 = i.to(tl.int64)
    pixel = i64 // c
    k = i64 % c
    row = pixel // w
    col = pixel % w
    src = (row * w + (w - 1 - col)) * c + k
    v = tl.load(image_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + i64, v, mask=mask)


def solve(image, out, H, W, C):
    BLOCK = 512
    total = H * W * C
    flip_bytes_kernel[(triton.cdiv(total, BLOCK),)](image, out, H, W, C, total, BLOCK=BLOCK)
