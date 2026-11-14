"""Render the Mandelbrot set.

counts is an int32 CUDA tensor of W*H values, row-major. For pixel
(col,row): cr=x_min+(col+0.5)*dx, ci=y_min+(row+0.5)*dy with
dx=(x_max-x_min)/W, dy=(y_max-y_min)/H. Iterate z=0; while n<max_iter and
|z|^2<=4, update z=z^2+c and n+=1. Write n for every pixel.
W,H <= 8192, max_iter <= 10,000. The checker allows 1% boundary differences.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def mandelbrot_kernel(counts_ptr, w, h, x_min, x_max, y_min, y_max, max_iter,
                      BW: tl.constexpr, BH: tl.constexpr):
    # TODO: one program owns a BW x BH pixel tile. Keep zr, zi and n per pixel;
    # stop updating pixels once |z|^2 > 4, and store n for every masked pixel.
    pass


def solve(counts, W, H, x_min, x_max, y_min, y_max, max_iter):
    BW, BH = 16, 16
    mandelbrot_kernel[(triton.cdiv(W, BW), triton.cdiv(H, BH))](
        counts, W, H, x_min, x_max, y_min, y_max, max_iter, BW=BW, BH=BH)
