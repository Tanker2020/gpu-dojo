import triton
import triton.language as tl


@triton.jit
def nn_kernel(points_ptr, queries_ptr, nearest_ptr, p_count, q_count, d,
              BQ: tl.constexpr, BP: tl.constexpr, DK: tl.constexpr):
    q = tl.program_id(0) * BQ + tl.arange(0, BQ)
    mask_q = q < q_count
    k = tl.arange(0, DK)
    mask_k = k < d
    qv = tl.load(queries_ptr + q[:, None].to(tl.int64) * d + k[None, :].to(tl.int64),
                 mask=mask_q[:, None] & mask_k[None, :], other=0.0)
    qnorm = tl.sum(qv * qv, axis=1)
    best = tl.full((BQ,), 3.4e38, tl.float32)
    best_idx = tl.zeros((BQ,), tl.int32)
    for base in range(0, p_count, BP):
        p = base + tl.arange(0, BP)
        mask_p = p < p_count
        pv = tl.load(points_ptr + p[:, None].to(tl.int64) * d + k[None, :].to(tl.int64),
                     mask=mask_p[:, None] & mask_k[None, :], other=0.0)
        pnorm = tl.sum(pv * pv, axis=1)
        dot = tl.dot(qv, tl.trans(pv), input_precision="ieee")
        dist = qnorm[:, None] + pnorm[None, :] - 2.0 * dot
        dist = tl.where(mask_p[None, :], dist, 3.4e38)
        dmin, idx = tl.min(dist, axis=1, return_indices=True, return_indices_tie_break_left=True)
        gi = base + idx
        better = dmin < best
        best = tl.where(better, dmin, best)
        best_idx = tl.where(better, gi, best_idx)
    tl.store(nearest_ptr + q, best_idx, mask=mask_q)


def solve(points, queries, nearest, P, Q, D):
    BQ, BP = 16, 128
    nn_kernel[(triton.cdiv(Q, BQ),)](points, queries, nearest, P, Q, D,
                                     BQ=BQ, BP=BP, DK=max(16, triton.next_power_of_2(D)))
