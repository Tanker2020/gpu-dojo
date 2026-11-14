import triton
import triton.language as tl


@triton.jit
def blur_h_kernel(image_ptr, weights_ptr, scratch_ptr, h, w, r, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < h * w
    y = idx // w
    x = idx % w
    acc = tl.zeros((BLOCK,), tl.float32)
    for d in range(0, 2 * r + 1):
        xx = tl.minimum(tl.maximum(x - r + d, 0), w - 1)
        acc += tl.load(image_ptr + y.to(tl.int64) * w + xx.to(tl.int64), mask=mask, other=0.0) * tl.load(weights_ptr + d)
    tl.store(scratch_ptr + idx.to(tl.int64), acc, mask=mask)


@triton.jit
def blur_v_kernel(scratch_ptr, weights_ptr, out_ptr, h, w, r, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < h * w
    y = idx // w
    x = idx % w
    acc = tl.zeros((BLOCK,), tl.float32)
    for d in range(0, 2 * r + 1):
        yy = tl.minimum(tl.maximum(y - r + d, 0), h - 1)
        acc += tl.load(scratch_ptr + yy.to(tl.int64) * w + x.to(tl.int64), mask=mask, other=0.0) * tl.load(weights_ptr + d)
    tl.store(out_ptr + idx.to(tl.int64), acc, mask=mask)


def solve(image, weights, out, H, W, R):
    import torch
    BLOCK = 1024
    scratch = torch.empty_like(image)
    grid = (triton.cdiv(H * W, BLOCK),)
    blur_h_kernel[grid](image, weights, scratch, H, W, R, BLOCK=BLOCK)
    blur_v_kernel[grid](scratch, weights, out, H, W, R, BLOCK=BLOCK)
