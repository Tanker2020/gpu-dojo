"""Sliding-window maximum.

x is float32 (N,), out is float32 (N-W+1) and starts uninitialized. N and W
are Python ints with 1 <= W <= min(N, 4096), 1 <= N <= 100,000,000; values are
finite and may all be negative. out[i] = max(x[i..i+W-1]) and is compared
exactly.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the maxima on the host.
"""
import triton
import triton.language as tl


@triton.jit
def level_kernel(src_ptr, dst_ptr, N, shift, BLOCK: tl.constexpr):
    # TODO: compute a doubling level: dst[i] = max(src[i], src[i+shift]) for
    # i + shift < N. Mask the tail and use 64-bit offsets.
    pass


@triton.jit
def finish_kernel(src_ptr, out_ptr, M, offset, BLOCK: tl.constexpr):
    # TODO: combine the two overlapping spans of the last level:
    # out[i] = max(src[i], src[i + offset]).
    pass


@triton.jit
def copy_kernel(src_ptr, out_ptr, M, BLOCK: tl.constexpr):
    # TODO: W == 1: copy x to out.
    pass


def solve(x, out, N, W):
    M = N - W + 1
    if W == 1:
        BLOCK = 1024
        copy_kernel[(triton.cdiv(M, BLOCK),)](x, out, M, BLOCK=BLOCK)
        return
    k = 1
    span = 1
    while span * 2 <= W:
        span *= 2
        k += 1
    BLOCK = 1024
    nb = triton.cdiv(N, BLOCK)
    import torch
    buf_a = torch.empty_like(x)
    buf_b = torch.empty_like(x)
    prev = x
    for j in range(1, k + 1):
        dst = buf_a if (j & 1) else buf_b
        level_kernel[(nb,)](prev, dst, N, 1 << (j - 1), BLOCK=BLOCK)
        prev = dst
    finish_kernel[(triton.cdiv(M, BLOCK),)](prev, out, M, W - span, BLOCK=BLOCK)
