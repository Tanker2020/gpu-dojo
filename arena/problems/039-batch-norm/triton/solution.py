import triton
import triton.language as tl


@triton.jit
def sum_partial_kernel(x_ptr, sums_ptr, n, c, BM: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    mask = (rows[:, None] < n) & (cols[None, :] < c)
    v = tl.load(x_ptr + rows[:, None].to(tl.int64) * c + cols[None, :].to(tl.int64), mask=mask, other=0.0)
    part = tl.sum(v, axis=0)
    tl.store(sums_ptr + tl.program_id(1) * c + cols, part, mask=cols < c)


@triton.jit
def mean_kernel(sums_ptr, mean_ptr, n, c, nrb, BC: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    acc = tl.zeros((BC,), tl.float32)
    for rb in range(nrb):
        acc += tl.load(sums_ptr + rb * c + cols, mask=cols < c, other=0.0)
    tl.store(mean_ptr + cols, acc / n, mask=cols < c)


@triton.jit
def centered_partial_kernel(x_ptr, mean_ptr, sqs_ptr, n, c, BM: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    mask = (rows[:, None] < n) & (cols[None, :] < c)
    v = tl.load(x_ptr + rows[:, None].to(tl.int64) * c + cols[None, :].to(tl.int64), mask=mask, other=0.0)
    mu = tl.load(mean_ptr + cols, mask=cols < c, other=0.0)
    d = v - mu[None, :]
    part = tl.sum(tl.where(mask, d * d, 0.0), axis=0)
    tl.store(sqs_ptr + tl.program_id(1) * c + cols, part, mask=cols < c)


@triton.jit
def rstd_kernel(sqs_ptr, rstd_ptr, n, c, nrb, eps, BC: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    acc = tl.zeros((BC,), tl.float32)
    for rb in range(nrb):
        acc += tl.load(sqs_ptr + rb * c + cols, mask=cols < c, other=0.0)
    tl.store(rstd_ptr + cols, tl.rsqrt(acc / n + eps), mask=cols < c)


@triton.jit
def normalize_kernel(x_ptr, mean_ptr, rstd_ptr, gamma_ptr, beta_ptr, out_ptr, n, c,
                     BM: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    mask = (rows[:, None] < n) & (cols[None, :] < c)
    offs = rows[:, None].to(tl.int64) * c + cols[None, :].to(tl.int64)
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    mu = tl.load(mean_ptr + cols, mask=cols < c, other=0.0)
    rs = tl.load(rstd_ptr + cols, mask=cols < c, other=0.0)
    g = tl.load(gamma_ptr + cols, mask=cols < c, other=0.0)
    b = tl.load(beta_ptr + cols, mask=cols < c, other=0.0)
    y = (v - mu[None, :]) * rs[None, :] * g[None, :] + b[None, :]
    tl.store(out_ptr + offs, y, mask=mask)


def solve(inp, gamma, beta, out, N, C, eps):
    import torch
    BM, BC = 128, 64
    nrb = triton.cdiv(N, BM)
    cb = triton.cdiv(C, BC)
    sums = torch.empty((nrb * C,), device=inp.device, dtype=torch.float32)
    sqs = torch.empty((nrb * C,), device=inp.device, dtype=torch.float32)
    mean = torch.empty((C,), device=inp.device, dtype=torch.float32)
    rstd = torch.empty((C,), device=inp.device, dtype=torch.float32)
    grid = (cb, nrb)
    sum_partial_kernel[grid](inp, sums, N, C, BM=BM, BC=BC)
    mean_kernel[(cb,)](sums, mean, N, C, nrb, BC=BC)
    centered_partial_kernel[grid](inp, mean, sqs, N, C, BM=BM, BC=BC)
    rstd_kernel[(cb,)](sqs, rstd, N, C, nrb, eps, BC=BC)
    normalize_kernel[grid](inp, mean, rstd, gamma, beta, out, N, C, BM=BM, BC=BC)
