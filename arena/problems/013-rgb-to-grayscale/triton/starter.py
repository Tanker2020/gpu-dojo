"""RGB to grayscale: gray[p] = 0.299*R + 0.587*G + 0.114*B.

rgb is a float32 CUDA tensor of 3*H*W interleaved values; pixel p uses
rgb[3p], rgb[3p+1], rgb[3p+2]. gray has H*W floats. H,W <= 10,000;
the largest test is 4096 x 4096. Use 64-bit offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def gray_kernel(rgb_ptr, gray_ptr, n_pixels, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK pixels; load the three interleaved values by
    # strided offsets (3*p, 3*p+1, 3*p+2) and store the weighted sum.
    pass


def solve(rgb, gray, H, W):
    BLOCK = 1024
    gray_kernel[(triton.cdiv(H * W, BLOCK),)](rgb, gray, H * W, BLOCK=BLOCK)
