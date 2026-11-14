"""2D valid cross-correlation.

image is float32 (H, W), kern is (KH, KW), out is (H-KH+1, W-KW+1).
KH,KW <= 31; H*W <= 70,000,000. It is cross-correlation (no kernel flip),
and the output is valid-mode. Mask the halo; use 64-bit offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def conv2d_kernel(image_ptr, kern_ptr, out_ptr, h, w, kh, kw,
                  BH: tl.constexpr, BW: tl.constexpr):
    # TODO: one program owns a BH x BW output tile. Loop over the KH x KW taps,
    # load the shifted image tile with a mask, and accumulate weight * value.
    pass


def solve(image, kern, out, H, W, KH, KW):
    BH, BW = 8, 32
    OH, OW = H - KH + 1, W - KW + 1
    conv2d_kernel[(triton.cdiv(OW, BW), triton.cdiv(OH, BH))](
        image, kern, out, H, W, KH, KW, BH=BH, BW=BW)
