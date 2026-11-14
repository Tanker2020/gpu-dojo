import math

import torch
import triton
import triton.language as tl


@triton.jit
def chunk_state_kernel(k_ptr, v_ptr, state_ptr, S, d, nch,
                       C: tl.constexpr, BD: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    tok = c * C + tl.arange(0, C)
    offs_d = tl.arange(0, BD)
    mask_t = tok < S
    mask_d = offs_d < d
    mask = mask_t[:, None] & mask_d[None, :]
    base = h.to(tl.int64) * S * d
    k = tl.load(k_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask, other=0.0)
    v = tl.load(v_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask, other=0.0)
    phik = tl.where(k > 0.0, k + 1.0, tl.exp(k))
    phik = tl.where(mask, phik, 0.0)

    ds = tl.dot(tl.trans(phik), v, input_precision="ieee")
    dz = tl.sum(phik, axis=0)

    E = d * d + d
    st = state_ptr + (h.to(tl.int64) * nch + c) * E
    a = tl.arange(0, BD)
    tl.store(st + a[:, None] * d + a[None, :], ds,
             mask=(a[:, None] < d) & (a[None, :] < d))
    tl.store(st + d * d + a, dz, mask=a < d)


@triton.jit
def chunk_prefix_kernel(state_ptr, nch, E, nbe, BE: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // nbe
    eb = pid % nbe
    offs = eb * BE + tl.arange(0, BE)
    mask = offs < E
    ptr = state_ptr + h.to(tl.int64) * nch * E + offs
    run = tl.zeros([BE], tl.float32)
    for c in range(0, nch):
        val = tl.load(ptr + c * E, mask=mask, other=0.0)
        tl.store(ptr + c * E, run, mask=mask)
        run += val


@triton.jit
def chunk_out_kernel(q_ptr, k_ptr, v_ptr, state_ptr, o_ptr, S, d, nch,
                     C: tl.constexpr, BD: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    tok = c * C + tl.arange(0, C)
    offs_d = tl.arange(0, BD)
    mask_t = tok < S
    mask_d = offs_d < d
    mask = mask_t[:, None] & mask_d[None, :]
    base = h.to(tl.int64) * S * d
    q = tl.load(q_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask, other=0.0)
    k = tl.load(k_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask, other=0.0)
    v = tl.load(v_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask, other=0.0)
    phiq = tl.where(q > 0.0, q + 1.0, tl.exp(q))
    phiq = tl.where(mask, phiq, 0.0)
    phik = tl.where(k > 0.0, k + 1.0, tl.exp(k))
    phik = tl.where(mask, phik, 0.0)

    A = tl.dot(phiq, tl.trans(phik), input_precision="ieee")
    A = tl.where(tok[:, None] >= tok[None, :], A, 0.0)

    E = d * d + d
    st = state_ptr + (h.to(tl.int64) * nch + c) * E
    a = tl.arange(0, BD)
    sprev = tl.load(st + a[:, None] * d + a[None, :], mask=(a[:, None] < d) & (a[None, :] < d),
                    other=0.0)
    zprev = tl.load(st + d * d + a, mask=a < d, other=0.0)

    out = tl.dot(phiq, sprev, input_precision="ieee")
    den = tl.sum(phiq * zprev[None, :], axis=1)
    out += tl.dot(A, v, input_precision="ieee")
    den += tl.sum(A, axis=1)
    out = out / (den + 1e-6)[:, None]
    tl.store(o_ptr + base + tok[:, None].to(tl.int64) * d + offs_d[None, :], out,
             mask=mask)


def solve(Q, K, V, output, H, S, d):
    C = 64
    BE = 256
    BD = max(16, triton.next_power_of_2(d))
    nch = (S + C - 1) // C
    E = d * d + d
    nbe = (E + BE - 1) // BE
    state = torch.empty((H * nch * E,), device=Q.device, dtype=torch.float32)
    chunk_state_kernel[(nch, H)](K, V, state, S, d, nch, C=C, BD=BD,
                                 num_warps=4, num_stages=2)
    chunk_prefix_kernel[(H * nbe,)](state, nch, E, nbe, BE=BE)
    chunk_out_kernel[(nch, H)](Q, K, V, state, output, S, d, nch, C=C, BD=BD,
                               num_warps=4, num_stages=2)
