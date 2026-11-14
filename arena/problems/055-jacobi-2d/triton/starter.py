"""Jacobi 5-point smoothing, T iterations, borders fixed.

in and out are float32 (H, W) row-major; in must not be modified. Each
iteration replaces every interior cell by the average of its four neighbours;
borders stay fixed. T can be 0 (copy input to out) up to 400. H*W <= 20M.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def jacobi_kernel(src_ptr, dst_ptr, h, w, BLOCK: tl.constexpr):
    # TODO: one lane owns one cell; borders copy their old value, interiors use
    # 0.25 * (left + right + up + down).
    pass



@triton.jit
def copy_kernel(*args):
    # TODO
    pass

def solve(inp, out, H, W, T):
    import torch
    BLOCK = 1024
    n = H * W
    grid = (triton.cdiv(n, BLOCK),)
    tmp = torch.empty_like(inp)
    a, b = inp, tmp
    for _ in range(T):
        jacobi_kernel[grid](a, b, H, W, BLOCK=BLOCK)
        a, b = b, a
    copy_kernel[grid](a, out, n, BLOCK=BLOCK)
