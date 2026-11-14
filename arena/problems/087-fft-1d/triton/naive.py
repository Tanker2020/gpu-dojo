# This naive version is slower because one program owns one FFT group and
# loops over that group's butterflies: early stages launch many programs but
# the late stages have only one or a handful of groups, so nearly all SMs sit
# idle. The solution instead tiles butterflies across the whole array, keeping
# thousands of independent 1024-wide programs at every stage.
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit(do_not_specialize=["n2"])
def copy_kernel(in_ptr, out_ptr, n2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n2
    tl.store(out_ptr + offs, tl.load(in_ptr + offs, mask=mask, other=0.0), mask=mask)


@triton.jit(do_not_specialize=["N", "logn"])
def bitrev_kernel(in_ptr, out_ptr, N, logn, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    rev = (tl.extra.cuda.libdevice.brev(offs) >> (32 - logn)) & (N - 1)
    re = tl.load(in_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(in_ptr + 2 * offs + 1, mask=mask, other=0.0)
    tl.store(out_ptr + 2 * rev, re, mask=mask)
    tl.store(out_ptr + 2 * rev + 1, im, mask=mask)


@triton.jit(do_not_specialize=["N", "h"])
def fft_group_kernel(in_ptr, out_ptr, N, h, invh: tl.float32, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    base = g * (2 * h)
    for j0 in range(0, h, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        mask = j < h
        i0 = base + j
        i1 = i0 + h
        ar = tl.load(in_ptr + 2 * i0, mask=mask, other=0.0)
        ai = tl.load(in_ptr + 2 * i0 + 1, mask=mask, other=0.0)
        br = tl.load(in_ptr + 2 * i1, mask=mask, other=0.0)
        bi = tl.load(in_ptr + 2 * i1 + 1, mask=mask, other=0.0)
        x = j.to(tl.float32) * invh
        wr = tl.extra.cuda.libdevice.cospi(x)
        wi = -tl.extra.cuda.libdevice.sinpi(x)
        tr = br * wr - bi * wi
        ti = br * wi + bi * wr
        tl.store(out_ptr + 2 * i0, ar + tr, mask=mask)
        tl.store(out_ptr + 2 * i0 + 1, ai + ti, mask=mask)
        tl.store(out_ptr + 2 * i1, ar - tr, mask=mask)
        tl.store(out_ptr + 2 * i1 + 1, ai - ti, mask=mask)


def solve(input, output, N):
    n2 = 2 * N
    if N == 1:
        copy_kernel[(1,)](input, output, n2, BLOCK=BLOCK)
        return
    logn = 0
    while (1 << logn) < N:
        logn += 1
    a = torch.empty((n2,), device=input.device, dtype=torch.float32)
    b = torch.empty((n2,), device=input.device, dtype=torch.float32)
    bitrev_kernel[(triton.cdiv(N, BLOCK),)](input, a, N, logn, BLOCK=BLOCK)
    src = a
    dst = b
    h = 1
    for _ in range(logn - 1):
        fft_group_kernel[(N // (2 * h),)](src, dst, N, h, 1.0 / h, BLOCK=BLOCK)
        src, dst = dst, src
        h *= 2
    fft_group_kernel[(N // (2 * h),)](src, output, N, h, 1.0 / h, BLOCK=BLOCK)
