"""Cross-entropy of a linear classifier without materializing the logits.

X is float32 (N, D), W is float32 (C, D) row-major (one row per class),
labels is int32 (N,) with 0 <= labels[i] < C, and loss is one float32 that
starts uninitialized. N, D and C are Python ints with N <= 65,536, D <= 4,096
and C <= 200,000.

loss = mean_i ( logsumexp_c(X[i] . W[c]) - X[i] . W[labels[i]] ).

The logits are never stored: each program owns BM rows and loops over class
tiles, accumulating X_tile . W_tile^T with tl.dot and folding every tile into
a running (maximum, rescaled sum) pair. The label logit is captured while its
class tile is in registers. A final atomic add contributes the block's share
of the mean.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch matmul/logsumexp may compute the answer on the host.
"""
import triton
import triton.language as tl


@triton.jit
def zero_loss(loss_ptr):
    tl.store(loss_ptr, 0.0)


@triton.jit
def ce_kernel(x_ptr, w_ptr, labels_ptr, loss_ptr, N, D, C,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < N
    cols_off = tl.arange(0, BN)
    k_off = tl.arange(0, BK)

    m_i = tl.full((BM,), -float("inf"), tl.float32)
    s_i = tl.zeros((BM,), tl.float32)
    label_z = tl.zeros((BM,), tl.float32)
    lab = tl.load(labels_ptr + rows, mask=rmask, other=0)

    for c0 in range(0, C, BN):
        cols = c0 + cols_off
        cmask = cols < C
        z = tl.zeros((BM, BN), tl.float32)
        for d0 in range(0, D, BK):
            ks = d0 + k_off
            kmask = ks < D
            x = tl.load(x_ptr + rows[:, None].to(tl.int64) * D + ks[None, :],
                        mask=rmask[:, None] & kmask[None, :], other=0.0)
            wt = tl.load(w_ptr + cols[None, :].to(tl.int64) * D + ks[:, None],
                         mask=cmask[None, :] & kmask[:, None], other=0.0)
            z += tl.dot(x, wt, input_precision="ieee")

        z = tl.where(cmask[None, :], z, -float("inf"))
        tile_m = tl.max(z, axis=1)
        m_new = tl.maximum(m_i, tile_m)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(z - m_new[:, None])
        s_i = s_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
        hit = cmask[None, :] & (cols[None, :] == lab[:, None])
        label_z += tl.sum(tl.where(hit, z, 0.0), axis=1)

    row_loss = m_i + tl.log(s_i) - label_z
    total = tl.sum(tl.where(rmask, row_loss, 0.0), axis=0)
    tl.atomic_add(loss_ptr, total / N)


def solve(X, W, labels, loss, N, D, C):
    BM, BN, BK = 32, 64, 64
    zero_loss[(1,)](loss)
    ce_kernel[(triton.cdiv(N, BM),)](X, W, labels, loss, N, D, C,
                                     BM=BM, BN=BN, BK=BK)
