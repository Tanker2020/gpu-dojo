# This naive version is slower because it treats the image as bytes: one
# program element per byte, with a modulo test to skip the alpha channel. The
# solution loads and stores four-byte pixels, so it issues a quarter of the
# memory instructions. It also uses tiny 64-byte blocks, so the launch
# overhead is much larger.
import triton
import triton.language as tl


@triton.jit
def invert_bytes_kernel(image_ptr, n_bytes, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n_bytes
    ch = i % 4
    v = tl.load(image_ptr + i, mask=mask, other=0)
    out = tl.where(ch == 3, v, 255 - v)
    tl.store(image_ptr + i, out, mask=mask)


def solve(image, H, W):
    BLOCK = 64
    n = 4 * H * W
    invert_bytes_kernel[(triton.cdiv(n, BLOCK),)](image, n, BLOCK=BLOCK)
