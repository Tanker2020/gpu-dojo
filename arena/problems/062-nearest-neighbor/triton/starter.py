"""Nearest neighbour: nearest[q] = argmin_p |queries[q]-points[p]|^2.

points is float32 (P, D), queries is (Q, D), nearest is int32 (Q) and starts
uninitialized. Ties go to the lowest point index. D <= 32; P*Q up to 4.3e9,
so the point list must be chunked. Coordinates are integers; distances are
exact in fp32.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def nn_kernel(points_ptr, queries_ptr, nearest_ptr, p_count, q_count, d,
              BQ: tl.constexpr, BP: tl.constexpr, DK: tl.constexpr):
    # TODO: one program owns BQ queries. Tile the points in chunks, compute the
    # (BQ, BP) distance tile, take the per-query minimum and merge chunks with
    # a strict < so the lowest index wins ties.
    pass


def solve(points, queries, nearest, P, Q, D):
    BQ, BP = 16, 128
    nn_kernel[(triton.cdiv(Q, BQ),)](points, queries, nearest, P, Q, D,
                                     BQ=BQ, BP=BP, DK=32)
