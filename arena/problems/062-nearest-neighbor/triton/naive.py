
# This naive version is slower because one program owns one query and scans the
# point list in 32-point vector chunks, computing every distance without tl.dot
# and without the query tile of the solution.
import triton
import triton.language as tl


@triton.jit
def nn_naive_kernel(points_ptr, queries_ptr, nearest_ptr, p_count, q_count, d,
                    BP: tl.constexpr, DK: tl.constexpr):
    q = tl.program_id(0)
    k = tl.arange(0, DK)
    mask_k = k < d
    qv = tl.load(queries_ptr + q.to(tl.int64) * d + k, mask=mask_k, other=0.0)
    best = 3.4e38
    best_idx = 0
    for base in range(0, p_count, BP):
        p = base + tl.arange(0, BP)
        mask_p = p < p_count
        pv = tl.load(points_ptr + p[:, None].to(tl.int64) * d + k[None, :].to(tl.int64),
                     mask=mask_p[:, None] & mask_k[None, :], other=0.0)
        diff = qv[None, :] - pv
        dist = tl.sum(diff * diff, axis=1)
        dist = tl.where(mask_p, dist, 3.4e38)
        dmin, idx = tl.min(dist, axis=0, return_indices=True, return_indices_tie_break_left=True)
        gi = base + idx
        better = dmin < best
        best = tl.where(better, dmin, best)
        best_idx = tl.where(better, gi, best_idx)
    tl.store(nearest_ptr + q, best_idx)


def solve(points, queries, nearest, P, Q, D):
    nn_naive_kernel[(Q,)](points, queries, nearest, P, Q, D,
                          BP=32, DK=triton.next_power_of_2(D))
