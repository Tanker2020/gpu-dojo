"""Invert the RGB channels of an RGBA image in place.

image is a uint8 CUDA tensor of 4*H*W bytes, one RGBA pixel per 4 bytes.
Invert R,G,B (`255 - value`); keep the alpha byte unchanged. H,W <= 10,000;
the benchmark is 6000 x 4000. Exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def invert_kernel(image_ptr, n_pixels, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK pixels. Load the four bytes of each pixel,
    # invert the first three, leave the fourth alone, and store them back.
    pass


def solve(image, H, W):
    BLOCK = 256
    invert_kernel[(triton.cdiv(H * W, BLOCK),)](image, H * W, BLOCK=BLOCK)
