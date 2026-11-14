"""All-pairs shortest paths with Floyd-Warshall.

W is int32 (V, V) row-major and must not be modified; D is int32 (V, V) and
starts uninitialized. Every entry of D must be written. W[i][i] = 0, every other
entry is INF = 1,000,000,000 (no edge) or an integer in [-1000, 1000]. Edges are
directed and there is no negative cycle, so every real distance is at most
2,047,000 in absolute value.

The k loop has to stay outermost: step k relaxes
    D[i][j] = min(D[i][j], D[i][k] + D[k][j])
for every (i, j), and row k / column k do not change during step k. All V^2
updates of one step are independent, so one kernel per k updates the whole
matrix in place; no host round trip is needed and the launch order enforces the
dependencies.

"No path" stays branch free: values are never larger than INF, so INF + INF =
2e9 fits in int32. A false value made from an INF endpoint is at least
INF - 2,047,000 > INF/2, while every real distance is <= 2,047,000, so a final
pass maps everything >= INF/2 back to exactly INF.
"""
import triton
import triton.language as tl

INF = 1000000000
HALF = INF // 2


@triton.jit
def fw_copy(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=m, other=0), mask=m)


@triton.jit
def fw_step(d_ptr, V, k, BM: tl.constexpr, BN: tl.constexpr):
    # One tile of the V x V matrix. dik and dkj live in row/column k, which the
    # step leaves unchanged, so reading them while other tiles are stored is safe.
    inf = 1000000000
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    rm = rows < V
    cm = cols < V
    dik = tl.load(d_ptr + rows * V + k, mask=rm, other=inf)
    dkj = tl.load(d_ptr + k * V + cols, mask=cm, other=inf)
    ptrs = d_ptr + rows[:, None] * V + cols[None, :]
    mask = rm[:, None] & cm[None, :]
    cur = tl.load(ptrs, mask=mask, other=inf)
    cand = dik[:, None] + dkj[None, :]
    tl.store(ptrs, tl.minimum(cur, cand), mask=mask)


@triton.jit
def fw_finish(d_ptr, n, half, inf, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(d_ptr + offs, mask=m, other=0)
    tl.store(d_ptr + offs, tl.where(v >= half, inf, v), mask=m)


def solve(W, D, V):
    n = V * V
    BLOCK = 1024
    fw_copy[(triton.cdiv(n, BLOCK),)](W, D, n, BLOCK=BLOCK)

    BM, BN = 8, 128
    grid = (triton.cdiv(V, BN), triton.cdiv(V, BM))
    for k in range(V):
        fw_step[grid](D, V, k, BM=BM, BN=BN, num_warps=4)

    fw_finish[(triton.cdiv(n, BLOCK),)](D, n, HALF, INF, BLOCK=BLOCK)
