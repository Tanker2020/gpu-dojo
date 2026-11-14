# This naive version is slower because every stage is its own kernel and the
# attention probabilities are materialized as an H x S x S tensor. That tensor
# holds up to H*S^2 floats (about 100M in the allowed range): the score kernel
# writes it once, the row softmax reads it three times, and the output product
# reads it once more, while the optimized version streams key tiles through an
# online softmax and never stores S x S. LayerNorm, the two residual adds and
# the GELU are also separate passes here, so x2, the MLP intermediate and the
# Wo product each travel through memory an extra time. Materializing the full
# score matrix also does the upper (masked) triangle of the causal product.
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
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    g = tl.load(g_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    tl.store(y_ptr + base + cols, d * rstd * g + b, mask=mask)


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
    tl.store(c_ptr + offs, acc, mask=mask)


@triton.jit
def add_kernel(a_ptr, b_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(o_ptr + offs, a + b, mask=mask)


@triton.jit
def gelu_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # 0.5 * x * (1 + tanh(z)) == x * sigmoid(2z), the reference tanh GELU.
    z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    tl.store(o_ptr + offs, x * tl.sigmoid(2.0 * z), mask=mask)


@triton.jit
def scores_kernel(q_ptr, k_ptr, s_ptr, S, D, dh, scale,
                  BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    # Materialize the full S x S score tile for one (query tile, key tile, head).
    q0 = tl.program_id(0) * BM
    j0 = tl.program_id(1) * BN
    hd = tl.program_id(2)
    rm = q0 + tl.arange(0, BM)
    rn = j0 + tl.arange(0, BN)
    fd = tl.arange(0, BD)
    col0 = hd * dh
    mask_m = rm < S
    mask_n = rn < S
    mask_d = fd < dh
    q = tl.load(q_ptr + rm[:, None].to(tl.int64) * D + (col0 + fd[None, :]),
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    k = tl.load(k_ptr + (col0 + fd[:, None]) + rn[None, :].to(tl.int64) * D,
                mask=mask_d[:, None] & mask_n[None, :], other=0.0)
    sc = tl.dot(q, k, input_precision="ieee") * scale
    offs = hd.to(tl.int64) * S * S + rm[:, None].to(tl.int64) * S + rn[None, :]
    tl.store(s_ptr + offs, sc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def softmax_kernel(s_ptr, S, BLOCK: tl.constexpr):
    # One program per (head, row): max over j <= row, exp-sum, then normalize
    # the same rows in place (three passes over the S x S buffer).
    pid = tl.program_id(0)
    hd = pid // S
    row = pid % S
    base = (hd.to(tl.int64) * S + row) * S
    cols = tl.arange(0, BLOCK)

    mx = -float("inf")
    for start in range(0, S, BLOCK):
        j = start + cols
        s = tl.load(s_ptr + base + j, mask=j < S, other=-float("inf"))
        s = tl.where(j <= row, s, -float("inf"))
        mx = tl.maximum(mx, tl.max(s, axis=0))

    z = 0.0
    for start in range(0, S, BLOCK):
        j = start + cols
        s = tl.load(s_ptr + base + j, mask=j < S, other=-float("inf"))
        s = tl.where(j <= row, s, -float("inf"))
        z = z + tl.sum(tl.exp(s - mx), axis=0)

    for start in range(0, S, BLOCK):
        j = start + cols
        s = tl.load(s_ptr + base + j, mask=j < S, other=-float("inf"))
        s = tl.where(j <= row, s, -float("inf"))
        tl.store(s_ptr + base + j, tl.exp(s - mx) / z, mask=j < S)


@triton.jit
def attn_out_kernel(p_ptr, v_ptr, o_ptr, S, D, dh,
                    BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    # The upper triangle of P is exactly zero, so the full key loop is causal.
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    hd = tl.program_id(1)
    fd = tl.arange(0, BD)
    col0 = hd * dh
    mask_m = rm < S
    mask_d = fd < dh
    pre = hd.to(tl.int64) * S * S
    acc = tl.zeros([BM, BD], tl.float32)
    for j0 in range(0, S, BN):
        rn = j0 + tl.arange(0, BN)
        mask_n = rn < S
        p = tl.load(p_ptr + pre + rm[:, None].to(tl.int64) * S + rn[None, :],
                    mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        v = tl.load(v_ptr + rn[:, None].to(tl.int64) * D + (col0 + fd[None, :]),
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = tl.dot(p, v, acc, input_precision="ieee")
    tl.store(o_ptr + rm[:, None].to(tl.int64) * D + (col0 + fd[None, :]), acc,
             mask=mask_m[:, None] & mask_d[None, :])


def solve(x, ln1_g, ln1_b, Wq, Wk, Wv, Wo, ln2_g, ln2_b, W1, W2, out, S, D, H, F):
    BM, BN, BK = 64, 64, 32
    BLOCK = 1024
    BLOCK_LN = max(2, triton.next_power_of_2(D))
    dh = D // H
    BD = max(16, triton.next_power_of_2(dh))
    scale = dh ** -0.5

    sd = S * D
    sf = S * F
    h1 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    q = torch.empty((sd,), device=x.device, dtype=torch.float32)
    k = torch.empty((sd,), device=x.device, dtype=torch.float32)
    v = torch.empty((sd,), device=x.device, dtype=torch.float32)
    a = torch.empty((sd,), device=x.device, dtype=torch.float32)
    ao = torch.empty((sd,), device=x.device, dtype=torch.float32)
    x2 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    h2 = torch.empty((sd,), device=x.device, dtype=torch.float32)
    m1 = torch.empty((sf,), device=x.device, dtype=torch.float32)
    m2 = torch.empty((sf,), device=x.device, dtype=torch.float32)
    mm = torch.empty((sd,), device=x.device, dtype=torch.float32)
    probs = torch.empty((H * S * S,), device=x.device, dtype=torch.float32)

    ln_warps = 1 if BLOCK_LN <= 64 else 4
    layernorm_kernel[(S,)](x, ln1_g, ln1_b, h1, D, 1e-5,
                           BLOCK=BLOCK_LN, num_warps=ln_warps)

    grid_sd = (triton.cdiv(S, BM), triton.cdiv(D, BN))
    matmul_kernel[grid_sd](h1, Wq, q, S, D, D, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    matmul_kernel[grid_sd](h1, Wk, k, S, D, D, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    matmul_kernel[grid_sd](h1, Wv, v, S, D, D, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)

    scores_kernel[(triton.cdiv(S, BM), triton.cdiv(S, BN), H)](
        q, k, probs, S, D, dh, scale, BM=BM, BN=BN, BD=BD,
        num_warps=4, num_stages=2)
    softmax_kernel[(H * S,)](probs, S, BLOCK=BLOCK, num_warps=4)
    attn_out_kernel[(triton.cdiv(S, BM), H)](
        probs, v, a, S, D, dh, BM=BM, BN=BN, BD=BD,
        num_warps=4, num_stages=2)

    matmul_kernel[grid_sd](a, Wo, ao, S, D, D, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    add_kernel[(triton.cdiv(sd, BLOCK),)](x, ao, x2, sd, BLOCK=BLOCK,
                                          num_warps=4)
    layernorm_kernel[(S,)](x2, ln2_g, ln2_b, h2, D, 1e-5,
                           BLOCK=BLOCK_LN, num_warps=ln_warps)

    grid_sf = (triton.cdiv(S, BM), triton.cdiv(F, BN))
    matmul_kernel[grid_sf](h2, W1, m1, S, F, D, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    gelu_kernel[(triton.cdiv(sf, BLOCK),)](m1, m2, sf, BLOCK=BLOCK, num_warps=4)
    matmul_kernel[grid_sd](m2, W2, mm, S, D, F, BM=BM, BN=BN, BK=BK,
                           num_warps=4, num_stages=2)
    add_kernel[(triton.cdiv(sd, BLOCK),)](x2, mm, out, sd, BLOCK=BLOCK,
                                          num_warps=4)
