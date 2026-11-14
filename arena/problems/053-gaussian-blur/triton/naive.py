# This naive version is slower because every output pixel performs the full
# (2R+1)^2 2D sum, reloading the neighbourhood from global memory; the solution
# is separable and does only 2*(2R+1) loads per pixel.
import triton
import triton.language as tl


@triton.jit
def blur_naive_kernel(image_ptr, weights_ptr, out_ptr, h, w, r, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < h * w
    y = idx // w
    x = idx % w
    acc = tl.zeros((BLOCK,), tl.float32)
    for dy in range(0, 2 * r + 1):
        yy = tl.minimum(tl.maximum(y - r + dy, 0), h - 1)
        for dx in range(0, 2 * r + 1):
            xx = tl.minimum(tl.maximum(x - r + dx, 0), w - 1)
            acc += tl.load(image_ptr + yy.to(tl.int64) * w + xx.to(tl.int64), mask=mask, other=0.0) * tl.load(weights_ptr + dy) * tl.load(weights_ptr + dx)
    tl.store(out_ptr + idx.to(tl.int64), acc, mask=mask)


def solve(image, weights, out, H, W, R):
    BLOCK = 512
    blur_naive_kernel[(triton.cdiv(H * W, BLOCK),)](image, weights, out, H, W, R, BLOCK=BLOCK)
