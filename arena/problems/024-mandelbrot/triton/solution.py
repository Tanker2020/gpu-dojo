import triton
import triton.language as tl


@triton.jit
def mandelbrot_kernel(counts_ptr, w, h, x_min, x_max, y_min, y_max, max_iter,
                      BW: tl.constexpr, BH: tl.constexpr):
    cols = tl.program_id(0) * BW + tl.arange(0, BW)
    rows = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = (cols[None, :] < w) & (rows[:, None] < h)
    dx = (x_max - x_min) / w
    dy = (y_max - y_min) / h
    cr = x_min + (cols[None, :].to(tl.float32) + 0.5) * dx
    ci = y_min + (rows[:, None].to(tl.float32) + 0.5) * dy
    zr = tl.zeros((BH, BW), tl.float32)
    zi = tl.zeros((BH, BW), tl.float32)
    n = tl.zeros((BH, BW), tl.int32)
    active = mask
    while tl.max(active.to(tl.int32)) > 0:
        zr2 = zr * zr
        zi2 = zi * zi
        keep = active & (n < max_iter) & (zr2 + zi2 <= 4.0)
        zr, zi = tl.where(keep, zr2 - zi2 + cr, zr), tl.where(keep, 2.0 * zr * zi + ci, zi)
        n += keep.to(tl.int32)
        active = keep
    offs = rows[:, None].to(tl.int64) * w + cols[None, :].to(tl.int64)
    tl.store(counts_ptr + offs, n, mask=mask)


def solve(counts, W, H, x_min, x_max, y_min, y_max, max_iter):
    BW, BH = 16, 16
    mandelbrot_kernel[(triton.cdiv(W, BW), triton.cdiv(H, BH))](
        counts, W, H, x_min, x_max, y_min, y_max, max_iter, BW=BW, BH=BH)
