"""Separable Gaussian-style blur with clamp-to-edge borders.

image and out are float32 (H, W); weights has 2R+1 entries, applied horizontally
then vertically. Coordinates clamp to the edge, even when R is larger than the
image. H*W <= 40,000,000; R <= 15. Two passes are allowed.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def blur_h_kernel(image_ptr, weights_ptr, scratch_ptr, h, w, r, BLOCK: tl.constexpr):
    # TODO: horizontal pass with clamped x coordinates into scratch.
    pass


@triton.jit
def blur_v_kernel(scratch_ptr, weights_ptr, out_ptr, h, w, r, BLOCK: tl.constexpr):
    # TODO: vertical pass over scratch with clamped y coordinates into out.
    pass


def solve(image, weights, out, H, W, R):
    import torch
    BLOCK = 1024
    scratch = torch.empty_like(image)
    grid = (triton.cdiv(H * W, BLOCK),)
    blur_h_kernel[grid](image, weights, scratch, H, W, R, BLOCK=BLOCK)
    blur_v_kernel[grid](scratch, weights, out, H, W, R, BLOCK=BLOCK)
