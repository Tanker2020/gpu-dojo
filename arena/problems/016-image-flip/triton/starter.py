"""Flip an H x W image with C interleaved bytes per pixel.

image and out are uint8 CUDA tensors of H*W*C bytes; C is 1..4.
Output pixel (row,col) copies input pixel (row, W-1-col), keeping the C
channel bytes in order. H,W <= 10,000; use 64-bit offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def flip_kernel(image_ptr, out_ptr, h, w, c, BW: tl.constexpr):
    # TODO: one program owns BW pixels of one row. Copy the C bytes from the
    # mirrored column in the same row; mask both the pixel and channel axes.
    pass


def solve(image, out, H, W, C):
    BW = 128
    flip_kernel[(triton.cdiv(W, BW), H)](image, out, H, W, C, BW=BW)
