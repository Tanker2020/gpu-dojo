# This naive version is slower because it makes TWO full passes over every
# class tile: one pass to find the row maximum and a second pass to accumulate
# exp(z - max) and the label logit. The solution folds each tile into a running
# max/sum immediately, so it computes every X . W^T tile once. The tile sizes
# are the same 32x64 blocks (64-wide K chunks).
import triton
import triton.language as tl


@triton.jit
def zero_loss(loss_ptr):
    tl.store(loss_ptr, 0.0)


@triton.jit
def ce_naive_kernel(x_ptr, w_ptr, labels_ptr, loss_ptr, N, D, C,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < N
    cols_off = tl.arange(0, BN)
    k_off = tl.arange(0, BK)
    lab = tl.load(labels_ptr + rows, mask=rmask, other=0)

    mx = tl.full((BM,), -float("inf"), tl.float32)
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
        mx = tl.maximum(mx, tl.max(z, axis=1))

    s = tl.zeros((BM,), tl.float32)
    label_z = tl.zeros((BM,), tl.float32)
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
        s += tl.sum(tl.exp(z - mx[:, None]), axis=1)
        hit = cmask[None, :] & (cols[None, :] == lab[:, None])
        label_z += tl.sum(tl.where(hit, z, 0.0), axis=1)

    row_loss = mx + tl.log(s) - label_z
    total = tl.sum(tl.where(rmask, row_loss, 0.0), axis=0)
    tl.atomic_add(loss_ptr, total / N)


def solve(X, W, labels, loss, N, D, C):
    BM, BN, BK = 32, 64, 64
    zero_loss[(1,)](loss)
    ce_naive_kernel[(triton.cdiv(N, BM),)](X, W, labels, loss, N, D, C,
                                           BM=BM, BN=BN, BK=BK)
