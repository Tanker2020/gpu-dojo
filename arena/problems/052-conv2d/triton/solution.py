import triton
import triton.language as tl


@triton.jit
def conv2d_kernel(image_ptr, kern_ptr, out_ptr, h, w, kh, kw,
                  BH: tl.constexpr, BW: tl.constexpr):
    oy = tl.program_id(1) * BH + tl.arange(0, BH)
    ox = tl.program_id(0) * BW + tl.arange(0, BW)
    oh = h - kh + 1
    ow = w - kw + 1
    mask = (oy[:, None] < oh) & (ox[None, :] < ow)
    acc = tl.zeros((BH, BW), tl.float32)
    for v in range(0, kh):
        for u in range(0, kw):
            val = tl.load(image_ptr + (oy[:, None] + v).to(tl.int64) * w + (ox[None, :] + u).to(tl.int64),
                          mask=mask, other=0.0)
            weight = tl.load(kern_ptr + v * kw + u)
            acc += val * weight
    tl.store(out_ptr + oy[:, None].to(tl.int64) * ow + ox[None, :].to(tl.int64), acc, mask=mask)


def solve(image, kern, out, H, W, KH, KW):
    BH, BW = 8, 32
    OH, OW = H - KH + 1, W - KW + 1
    conv2d_kernel[(triton.cdiv(OW, BW), triton.cdiv(OH, BH))](
        image, kern, out, H, W, KH, KW, BH=BH, BW=BW)
