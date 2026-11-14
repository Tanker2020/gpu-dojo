import triton
import triton.language as tl


@triton.jit
def nchw_to_nhwc_kernel(in_ptr, out_ptr, n, c, hw, BP: tl.constexpr, BC: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    ch = tl.program_id(1) * BC + tl.arange(0, BC)
    img = tl.program_id(2)
    mask = (p[None, :] < hw) & (ch[:, None] < c)
    src = img.to(tl.int64) * c * hw + ch[:, None].to(tl.int64) * hw + p[None, :].to(tl.int64)
    v = tl.load(in_ptr + src, mask=mask, other=0.0)
    dst = img.to(tl.int64) * hw * c + p[None, :].to(tl.int64) * c + ch[:, None].to(tl.int64)
    tl.store(out_ptr + dst, v, mask=mask)


def solve(inp, out, N, C, H, W):
    BP, BC = 64, 16
    HW = H * W
    nchw_to_nhwc_kernel[(triton.cdiv(HW, BP), triton.cdiv(C, BC), N)](
        inp, out, N, C, HW, BP=BP, BC=BC)
