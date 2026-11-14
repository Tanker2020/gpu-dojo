# This naive version is slower because it materializes the M x N score matrix
# (overwritten with P) and a second M x N matrix for dP (overwritten with dS)
# in global memory, up to 2 x 256 MiB at M = N = 8,192, and then re-reads them
# through eight separate kernels: scores, the three-pass row softmax, dV, dP,
# the delta row sums, the dS product in place, dQ and dK.  Every pass streams a
# whole M x N matrix from DRAM, so its traffic grows with M * N (about 1.8 GB at
# 4,096 x 4,096), while the fused solution keeps only 64 x 64 tiles and two
# numbers per query row in flight.  The five products here are also run as
# plain 16 x 16 tl.dot tiles with one warp each and 16-wide row chunks, which
# have less data reuse and more loop iterations than the solution's larger tiles.
import torch
import triton
import triton.language as tl


@triton.jit
def _scores_kernel(q_ptr, k_ptr, s_ptr, M, N, d, scale,
                   BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, BD)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_d = offs_d < d
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :], other=0.0)
    s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
    tl.store(s_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], s,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_rows_kernel(p_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row.to(tl.int64) * N

    mx = -float("inf")
    for start in range(0, N, BLOCK):
        cols = start + offs
        v = tl.load(p_ptr + base + cols, mask=cols < N, other=-float("inf"))
        mx = tl.maximum(mx, tl.max(v, axis=0))

    z = 0.0
    for start in range(0, N, BLOCK):
        cols = start + offs
        v = tl.load(p_ptr + base + cols, mask=cols < N, other=-float("inf"))
        z += tl.sum(tl.exp(v - mx), axis=0)

    for start in range(0, N, BLOCK):
        cols = start + offs
        v = tl.load(p_ptr + base + cols, mask=cols < N, other=0.0)
        tl.store(p_ptr + base + cols, tl.exp(v - mx) / z, mask=cols < N)


@triton.jit
def _dv_kernel(p_ptr, do_ptr, dv_ptr, M, N, dv,
               BN: tl.constexpr, BM: tl.constexpr, BDV: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BDV)
    mask_n = offs_n < N
    mask_c = offs_c < dv
    acc = tl.zeros([BN, BDV], tl.float32)
    for start in range(0, M, BM):
        offs_m = start + tl.arange(0, BM)
        mask_m = offs_m < M
        p = tl.load(p_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * dv + offs_c[None, :],
                     mask=mask_m[:, None] & mask_c[None, :], other=0.0)
        acc += tl.dot(tl.trans(p), do, input_precision="ieee")
    tl.store(dv_ptr + offs_n[:, None].to(tl.int64) * dv + offs_c[None, :], acc,
             mask=mask_n[:, None] & mask_c[None, :])


@triton.jit
def _dp_kernel(do_ptr, v_ptr, dp_ptr, M, N, dv,
               BM: tl.constexpr, BN: tl.constexpr, BDV: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c = tl.arange(0, BDV)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_c = offs_c < dv
    do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * dv + offs_c[None, :],
                 mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * dv + offs_c[None, :],
                mask=mask_n[:, None] & mask_c[None, :], other=0.0)
    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    tl.store(dp_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], dp,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _delta_kernel(p_ptr, dp_ptr, delta_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row.to(tl.int64) * N
    acc = 0.0
    for start in range(0, N, BLOCK):
        cols = start + offs
        m = cols < N
        p = tl.load(p_ptr + base + cols, mask=m, other=0.0)
        dp = tl.load(dp_ptr + base + cols, mask=m, other=0.0)
        acc += tl.sum(p * dp, axis=0)
    tl.store(delta_ptr + row, acc, mask=row < M)


@triton.jit
def _ds_kernel(p_ptr, dp_ptr, delta_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    base = row.to(tl.int64) * N
    delta = tl.load(delta_ptr + row, mask=row < M, other=0.0)
    for start in range(0, N, BLOCK):
        cols = start + offs
        m = cols < N
        p = tl.load(p_ptr + base + cols, mask=m, other=0.0)
        dp = tl.load(dp_ptr + base + cols, mask=m, other=0.0)
        tl.store(dp_ptr + base + cols, p * (dp - delta), mask=m)


@triton.jit
def _dq_kernel(ds_ptr, k_ptr, dq_ptr, M, N, d, scale,
               BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, BD)
    mask_m = offs_m < M
    mask_d = offs_d < d
    acc = tl.zeros([BM, BD], tl.float32)
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        mask_n = offs_n < N
        ds = tl.load(ds_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
                     mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc += tl.dot(ds, k, input_precision="ieee")
    tl.store(dq_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
             acc * scale, mask=mask_m[:, None] & mask_d[None, :])


@triton.jit
def _dk_kernel(ds_ptr, q_ptr, dk_ptr, M, N, d, scale,
               BN: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, BD)
    mask_n = offs_n < N
    mask_d = offs_d < d
    acc = tl.zeros([BN, BD], tl.float32)
    for start in range(0, M, BM):
        offs_m = start + tl.arange(0, BM)
        mask_m = offs_m < M
        ds = tl.load(ds_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
                     mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        acc += tl.dot(tl.trans(ds), q, input_precision="ieee")
    tl.store(dk_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
             acc * scale, mask=mask_n[:, None] & mask_d[None, :])


def solve(Q, K, V, dO, dQ, dK, dV, M, N, d, dv):
    BM, BN = 16, 16
    BLOCK = 16
    BD = max(16, triton.next_power_of_2(d))
    BDV = max(16, triton.next_power_of_2(dv))
    scale = d ** -0.5

    p = torch.empty((M, N), device=Q.device, dtype=torch.float32)
    dp = torch.empty((M, N), device=Q.device, dtype=torch.float32)
    delta = torch.empty((M,), device=Q.device, dtype=torch.float32)

    grid_2d = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _scores_kernel[grid_2d](Q, K, p, M, N, d, scale,
                            BM=BM, BN=BN, BD=BD, num_warps=1, num_stages=1)
    _softmax_rows_kernel[(M,)](p, N, BLOCK=BLOCK, num_warps=4)
    _dv_kernel[(triton.cdiv(N, BN),)](p, dO, dV, M, N, dv,
                                      BN=BN, BM=BM, BDV=BDV,
                                      num_warps=1, num_stages=1)
    _dp_kernel[grid_2d](dO, V, dp, M, N, dv,
                        BM=BM, BN=BN, BDV=BDV, num_warps=1, num_stages=1)
    _delta_kernel[(M,)](p, dp, delta, M, N, BLOCK=BLOCK, num_warps=4)
    _ds_kernel[(M,)](p, dp, delta, M, N, BLOCK=BLOCK, num_warps=4)
    _dq_kernel[(triton.cdiv(M, BM),)](dp, K, dQ, M, N, d, scale,
                                      BM=BM, BN=BN, BD=BD,
                                      num_warps=1, num_stages=1)
    _dk_kernel[(triton.cdiv(N, BN),)](dp, Q, dK, M, N, d, scale,
                                      BN=BN, BM=BM, BD=BD,
                                      num_warps=1, num_stages=1)
