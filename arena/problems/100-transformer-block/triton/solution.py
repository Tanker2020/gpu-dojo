import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_kernel(x_ptr, g_ptr, b_ptr, y_ptr, D, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = row.to(tl.int64) * D
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / D
    # second pass: centred squares, so a large mean does not cancel the variance
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    g = tl.load(g_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    tl.store(y_ptr + base + cols, d * rstd * g + b, mask=mask)


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, res_ptr, M, N, K, MODE: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C = A @ B, with an optional epilogue: MODE 1 adds the residual R,
    # MODE 2 applies the tanh GELU.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rk[:, None].to(tl.int64) * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    offs = rm[:, None].to(tl.int64) * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if MODE == 1:
        res = tl.load(res_ptr + offs, mask=mask, other=0.0)
        acc = acc + res
    if MODE == 2:
        # 0.5 * u * (1 + tanh(z)) == u * sigmoid(2z), evaluated stably.
        z = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        acc = acc * tl.sigmoid(2.0 * z)
    tl.store(c_ptr + offs, acc, mask=mask)


@triton.jit
def attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, D, dh, scale,
                BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    # One program per (query tile, head); keys are streamed with an online softmax.
    pid_m = tl.program_id(0)
    hd = tl.program_id(1)
    q0 = pid_m * BM
    rm = q0 + tl.arange(0, BM)
    fd = tl.arange(0, BD)
    col0 = hd * dh
    mask_m = rm < S
    mask_d = fd < dh

    q = tl.load(q_ptr + rm[:, None].to(tl.int64) * D + (col0 + fd[None, :]),
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, BD], tl.float32)

    # causal: query row i only needs keys j <= i
    jend = tl.minimum(S, q0 + BM)
    for j0 in range(0, jend, BN):
        rn = j0 + tl.arange(0, BN)
        mask_n = rn < S
        k = tl.load(k_ptr + rn[:, None].to(tl.int64) * D + (col0 + fd[None, :]),
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        qk = tl.where(mask_n[None, :] & (rn[None, :] <= rm[:, None]),
                      qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptr + rn[:, None].to(tl.int64) * D + (col0 + fd[None, :]),
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = tl.dot(p, v, acc, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None].to(tl.int64) * D + (col0 + fd[None, :]), acc,
             mask=mask_m[:, None] & mask_d[None, :])


def solve(x, ln1_g, ln1_b, Wq, Wk, Wv, Wo, ln2_g, ln2_b, W1, W2, out, S, D, H, F):
    BM, BN, BK = 64, 64, 32
    ABM, ABN = 32, 64
    BLOCK_LN = max(2, triton.next_power_of_2(D))
    dh = D // H
    BD = max(16, triton.next_power_of_2(dh))
    scale = dh ** -0.5

    sd = S * D
    h1 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    q = torch.empty((sd,), device=x.device, dtype=torch.float32)
    k = torch.empty((sd,), device=x.device, dtype=torch.float32)
    v = torch.empty((sd,), device=x.device, dtype=torch.float32)
    a = torch.empty((sd,), device=x.device, dtype=torch.float32)
    x2 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    h2 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    m1 = torch.empty((S * F,), device=x.device, dtype=torch.float32)

    ln_warps = 1 if BLOCK_LN <= 64 else 4
    layernorm_kernel[(S,)](x, ln1_g, ln1_b, h1, D, 1e-5,
                           BLOCK=BLOCK_LN, num_warps=ln_warps)

    grid_sd = (triton.cdiv(S, BM), triton.cdiv(D, BN))
    matmul_kernel[grid_sd](h1, Wq, q, h1, S, D, D, MODE=0, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    matmul_kernel[grid_sd](h1, Wk, k, h1, S, D, D, MODE=0, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    matmul_kernel[grid_sd](h1, Wv, v, h1, S, D, D, MODE=0, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)

    attn_kernel[(triton.cdiv(S, ABM), H)](q, k, v, a, S, D, dh, scale,
                                         BM=ABM, BN=ABN, BD=BD,
                                         num_warps=4, num_stages=2)

    # x2 = x + attention @ Wo
    matmul_kernel[grid_sd](a, Wo, x2, x, S, D, D, MODE=1, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    layernorm_kernel[(S,)](x2, ln2_g, ln2_b, h2, D, 1e-5,
                           BLOCK=BLOCK_LN, num_warps=ln_warps)

    # m1 = gelu(h2 @ W1)
    grid_sf = (triton.cdiv(S, BM), triton.cdiv(F, BN))
    matmul_kernel[grid_sf](h2, W1, m1, h2, S, F, D, MODE=2, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)

    # out = x2 + m1 @ W2
    matmul_kernel[grid_sd](m1, W2, out, x2, S, D, F, MODE=1, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
