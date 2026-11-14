
# This naive version is slower because one program owns a flat block of output
# pixels and derives (row, col) per element; it loops over all taps with 1D
# loads, so the 2D halo reuse of the solution is lost.
import triton
import triton.language as tl


@triton.jit
def conv2d_flat_kernel(image_ptr, kern_ptr, out_ptr, h, w, kh, kw, oh, ow, total, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    oy = idx // ow
    ox = idx % ow
    acc = tl.zeros((BLOCK,), tl.float32)
    for v in range(0, kh):
        for u in range(0, kw):
            val = tl.load(image_ptr + (oy + v).to(tl.int64) * w + (ox + u).to(tl.int64),
                          mask=mask, other=0.0)
            acc += val * tl.load(kern_ptr + v * kw + u)
    tl.store(out_ptr + idx.to(tl.int64), acc, mask=mask)


def solve(image, kern, out, H, W, KH, KW):
    OH, OW = H - KH + 1, W - KW + 1
    BLOCK = 32
    conv2d_flat_kernel[(triton.cdiv(OH * OW, BLOCK),)](
        image, kern, out, H, W, KH, KW, OH, OW, OH * OW, BLOCK=BLOCK)
