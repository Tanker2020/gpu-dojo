"""Forward 1-D FFT of interleaved complex float32 data.

input and output are float32 (2*N,) holding N complex numbers as (re, im)
pairs; output starts uninitialized and input must not be modified. N is a
Python int, N = 2^m with 0 <= m <= 24 (1 <= N <= 16,777,216).

Computes X[k] = sum_n x[n] * exp(-2*pi*i*n*k/N) (minus sign, no 1/N scaling)
with an iterative radix-2 Cooley-Tukey:
  * bitrev_kernel writes the input in bit-reversed order into a scratch
    buffer (N = 1 is a plain copy of the two floats);
  * one fft_stage_kernel per stage h = 1, 2, 4, ... N/2 reads one buffer and
    writes the other, so the two buffers ping-pong and the last stage writes
    `output`. Stage h does the butterflies
        a' = a + w*b,   b' = a - w*b,   w = exp(-2*pi*i*j/(2h)),  0 <= j < h,
    for every group of 2h consecutive samples.
Twiddles are computed directly from the exact angle j/h with cospi/sinpi
(h is a power of two, so j.to(float32) * (1/h) is exact); there is no
recurrence and no twiddle table.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch.fft may compute the answer on the host.
"""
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


@triton.jit(do_not_specialize=["N", "logh"])
def fft_stage_kernel(in_ptr, out_ptr, N, logh, invh: tl.float32, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid * BLOCK + tl.arange(0, BLOCK)
    mask = b < (N >> 1)
    h = 1 << logh
    group = b >> logh
    j = b & (h - 1)
    i0 = (group << (logh + 1)) + j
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
    for s in range(logn - 1):
        fft_stage_kernel[(triton.cdiv(N >> 1, BLOCK),)](src, dst, N, s, 1.0 / (1 << s), BLOCK=BLOCK)
        src, dst = dst, src
    fft_stage_kernel[(triton.cdiv(N >> 1, BLOCK),)](src, output, N, logn - 1,
                                                    1.0 / (1 << (logn - 1)), BLOCK=BLOCK)
