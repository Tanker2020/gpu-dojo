"""Forward 1-D FFT of interleaved complex float32 data.

input and output are float32 (2*N,) holding N complex numbers as (re, im)
pairs; output starts uninitialized and input must not be modified. N is a
Python int, N = 2^m with 0 <= m <= 24 (1 <= N <= 16,777,216).

Planned iterative radix-2 Cooley-Tukey:
  * bitrev_kernel writes the input in bit-reversed sample order into a scratch
    buffer (N = 1 is a plain copy of the two floats);
  * one fft_stage_kernel per stage h = 1, 2, 4, ... N/2 reads one buffer and
    writes the other (ping-pong; the last stage writes `output`). Stage h
    covers every group of 2h consecutive samples:
        a' = a + w*b,   b' = a - w*b,   w = exp(-2*pi*i*j/(2h)),  0 <= j < h.
Twiddles are computed directly from the exact angle j/h with cospi/sinpi
(h is a power of two, so j.to(float32) * (1/h) is exact), not by a recurrence.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch.fft may compute the answer on the host.
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit(do_not_specialize=["n2"])
def copy_kernel(in_ptr, out_ptr, n2, BLOCK: tl.constexpr):
    # TODO: copy the 2*N floats (the N = 1 case).
    pass


@triton.jit(do_not_specialize=["N", "logn"])
def bitrev_kernel(in_ptr, out_ptr, N, logn, BLOCK: tl.constexpr):
    # TODO: rev = (brev(offs) >> (32 - logn)) & (N - 1); store sample `offs`
    # at complex position `rev` (re and im separately).
    pass


@triton.jit(do_not_specialize=["N", "logh"])
def fft_stage_kernel(in_ptr, out_ptr, N, logh, invh: tl.float32, BLOCK: tl.constexpr):
    # TODO: one program handles BLOCK butterflies b < N/2; group = b >> logh,
    # j = b & (1 << logh) - 1, i0 = (group << (logh + 1)) + j, i1 = i0 + h;
    # w = cospi(j/h) - i*sinpi(j/h); store a + w*b at i0 and a - w*b at i1.
    pass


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
    # TODO: bit-reverse into `a`, then log2(N) butterfly stages, ping-ponging
    # a and b; the last stage must write `output`.
    bitrev_kernel[(triton.cdiv(N, BLOCK),)](input, a, N, logn, BLOCK=BLOCK)
    src = a
    dst = b
    for s in range(logn - 1):
        fft_stage_kernel[(triton.cdiv(N >> 1, BLOCK),)](src, dst, N, s, 1.0 / (1 << s), BLOCK=BLOCK)
        src, dst = dst, src
    fft_stage_kernel[(triton.cdiv(N >> 1, BLOCK),)](src, output, N, logn - 1,
                                                    1.0 / (1 << (logn - 1)), BLOCK=BLOCK)
