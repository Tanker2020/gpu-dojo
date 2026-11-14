# This naive version is slower because dgamma and dbeta are a separate kernel
# with one program per column and a scalar walk over all N rows. It re-reads x,
# dy, mean and rstd in a third full pass, while the solution folds the float64
# column partials into the already-running dx tile. The stats and dx kernels
# use the same block sizes as the solution.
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
    rstd = 1.0 / tl.sqrt(var / D + eps)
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
              dx_ptr, N, D, BR: tl.constexpr, BC: tl.constexpr):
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


@triton.jit
def dgb_kernel(x_ptr, dy_ptr, gamma_ptr, mean_ptr, rstd_ptr, dgamma_ptr,
               dbeta_ptr, N, D):
    j = tl.program_id(0)
    gv = tl.load(gamma_ptr + j)
    dg = 0.0
    db = 0.0
    for i in range(0, N):
        base = i.to(tl.int64) * D + j
        xv = tl.load(x_ptr + base)
        dv = tl.load(dy_ptr + base)
        mn = tl.load(mean_ptr + i)
        rs = tl.load(rstd_ptr + i)
        xh = (xv - mn) * rs
        dg += dv * xh
        db += dv
    tl.store(dgamma_ptr + j, dg)
    tl.store(dbeta_ptr + j, db)


def solve(dy, x, gamma, dx, dgamma, dbeta, N, D, eps):
    mean = torch.empty((N,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
    aa = torch.empty((N,), device=x.device, dtype=torch.float32)
    bb = torch.empty((N,), device=x.device, dtype=torch.float32)
    stats_kernel[(N,)](x, dy, gamma, mean, rstd, aa, bb, N, D, eps, BC=256)
    BR, BC = 64, 128
    dx_kernel[(triton.cdiv(N, BR), triton.cdiv(D, BC))](
        x, dy, gamma, mean, rstd, aa, bb, dx, N, D, BR=BR, BC=BC)
    dgb_kernel[(D,)](x, dy, gamma, mean, rstd, dgamma, dbeta, N, D)
