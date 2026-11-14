"""NCHW to NHWC layout conversion.

in is float32 (N, C, H, W) row-major; out is float32 (N, H, W, C).
N*C*H*W <= 134,000,000; use 64-bit offsets. Every output element must be
written; a functional transpose per image is enough here (the CUDA bank-conflict
tiling exercise is not exposed in Triton).
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def nchw_to_nhwc_kernel(in_ptr, out_ptr, n, c, hw, BP: tl.constexpr, BC: tl.constexpr):
    # TODO: load a (BC, BP) tile from channel-major input and store it at the
    # same (pixel, channel) positions in pixel-major output.
    pass


def solve(inp, out, N, C, H, W):
    BP, BC = 64, 16
    HW = H * W
    nchw_to_nhwc_kernel[(triton.cdiv(HW, BP), triton.cdiv(C, BC), N)](
        inp, out, N, C, HW, BP=BP, BC=BC)
