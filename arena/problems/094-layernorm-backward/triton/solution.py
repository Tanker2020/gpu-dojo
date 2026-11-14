"""Backward pass of layer normalization.

dy, x are float32 (N, D); gamma is (D,); dx (N, D), dgamma (D,) and dbeta (D,)
start uninitialized. N, D are Python ints, eps is a positive float.

For each row: mean = sum(x)/D, var = sum((x-mean)^2)/D, rstd = 1/sqrt(var+eps),
xhat = (x-mean)*rstd, g = dy*gamma.
  dx     = rstd * (g - mean_j(g) - xhat * mean_j(g*xhat))
  dgamma = sum_i dy_i * xhat_i
  dbeta  = sum_i dy_i
The row statistics kernel uses two passes over x (mean, then variance) so a
large mean cannot destroy the variance. The dx kernel recomputes xhat from the
stored mean/rstd and accumulates dgamma/dbeta in float64 with one atomic per
(row tile, column tile); a tiny finalize kernel converts them to float32.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch operation may compute the gradients on the host.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def stats_kernel(x_ptr, dy_ptr, gamma_ptr, mean_ptr, rstd_ptr, a_ptr, b_ptr,
                 N, D, eps, BC: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BC)
    base = row.to(tl.int64) * D
    total = 0.0
    for c0 in range(0, D, BC):
        j = c0 + off
        m = j < D
        total += tl.sum(tl.load(x_ptr + base + j, mask=m, other=0.0), axis=0)
    mean = total / D
    var = 0.0
    for c0 in range(0, D, BC):
        j = c0 + off
        m = j < D
        xv = tl.load(x_ptr + base + j, mask=m, other=0.0)
        diff = xv - mean
        var += tl.sum(tl.where(m, diff * diff, 0.0), axis=0)
    var = var / D
    rstd = 1.0 / tl.sqrt(var + eps)
    aa = 0.0
    bb = 0.0
    for c0 in range(0, D, BC):
        j = c0 + off
        m = j < D
        xv = tl.load(x_ptr + base + j, mask=m, other=0.0)
        dv = tl.load(dy_ptr + base + j, mask=m, other=0.0)
        gv = tl.load(gamma_ptr + j, mask=m, other=0.0)
        xh = (xv - mean) * rstd
        g = dv * gv
        aa += tl.sum(tl.where(m, g, 0.0), axis=0)
        bb += tl.sum(tl.where(m, g * xh, 0.0), axis=0)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)
    tl.store(a_ptr + row, aa / D)
    tl.store(b_ptr + row, bb / D)


@triton.jit
def dx_kernel(x_ptr, dy_ptr, gamma_ptr, mean_ptr, rstd_ptr, a_ptr, b_ptr,
              dx_ptr, dg64_ptr, db64_ptr, N, D,
              BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rm = rows < N
    cm = cols < D
    base = rows[:, None].to(tl.int64) * D + cols[None, :]
    mask = rm[:, None] & cm[None, :]
    xv = tl.load(x_ptr + base, mask=mask, other=0.0)
    dv = tl.load(dy_ptr + base, mask=mask, other=0.0)
    gv = tl.load(gamma_ptr + cols, mask=cm, other=0.0)
    mean = tl.load(mean_ptr + rows, mask=rm, other=0.0)
    rstd = tl.load(rstd_ptr + rows, mask=rm, other=0.0)
    aa = tl.load(a_ptr + rows, mask=rm, other=0.0)
    bb = tl.load(b_ptr + rows, mask=rm, other=0.0)
    xh = (xv - mean[:, None]) * rstd[:, None]
    g = dv * gv[None, :]
    dxv = rstd[:, None] * (g - aa[:, None] - xh * bb[:, None])
    tl.store(dx_ptr + base, dxv, mask=mask)
    # Column sums are accumulated in float64 to keep cancellation under control.
    dg = tl.sum(tl.where(mask, dv * xh, 0.0).to(tl.float64), axis=0)
    db = tl.sum(tl.where(mask, dv, 0.0).to(tl.float64), axis=0)
    tl.atomic_add(dg64_ptr + cols, dg, mask=cm)
    tl.atomic_add(db64_ptr + cols, db, mask=cm)


@triton.jit
def finalize_kernel(dg64_ptr, db64_ptr, dgamma_ptr, dbeta_ptr, D,
                    BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = cols < D
    tl.store(dgamma_ptr + cols, tl.load(dg64_ptr + cols, mask=m, other=0.0).to(tl.float32),
             mask=m)
    tl.store(dbeta_ptr + cols, tl.load(db64_ptr + cols, mask=m, other=0.0).to(tl.float32),
             mask=m)


def solve(dy, x, gamma, dx, dgamma, dbeta, N, D, eps):
    mean = torch.empty((N,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
    aa = torch.empty((N,), device=x.device, dtype=torch.float32)
    bb = torch.empty((N,), device=x.device, dtype=torch.float32)
    dg64 = torch.zeros((D,), device=x.device, dtype=torch.float64)
    db64 = torch.zeros((D,), device=x.device, dtype=torch.float64)
    stats_kernel[(N,)](x, dy, gamma, mean, rstd, aa, bb, N, D, eps, BC=256)
    BR, BC = 64, 128
    dx_kernel[(triton.cdiv(N, BR), triton.cdiv(D, BC))](
        x, dy, gamma, mean, rstd, aa, bb, dx, dg64, db64, N, D, BR=BR, BC=BC)
    finalize_kernel[(triton.cdiv(D, 1024),)](dg64, db64, dgamma, dbeta, D, BLOCK=1024)
