"""All-pairs shortest paths with Floyd-Warshall.

W is int32 (V, V) row-major and must not be modified; D is int32 (V, V) and
starts uninitialized. Every entry of D must be written. W[i][i] = 0, every other
entry is INF = 1,000,000,000 (no edge) or an integer in [-1000, 1000]. Edges are
directed and there is no negative cycle, so every real distance is at most
2,047,000 in absolute value.

Rules: the answer must be computed by @triton.jit kernels that you launch; no
torch operation may copy W into D or do the relaxations. The k loop must stay
outermost: step k is D[i][j] = min(D[i][j], D[i][k] + D[k][j]) for all i, j, and
all V^2 updates inside one step are independent.
"""
import triton
import triton.language as tl

INF = 1000000000


@triton.jit
def fw_copy(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    # TODO: every entry of D must be written: a masked copy of W into D.
    pass


@triton.jit
def fw_step(d_ptr, V, k, BM: tl.constexpr, BN: tl.constexpr):
    # TODO: one kernel per k. Tile of BM rows x BN columns: load D[i][k] once
    # per row, D[k][j] once per column, then store
    # min(D[i][j], D[i][k] + D[k][j]) with a mask for the edges of the matrix.
    # Do not branch on INF: INF + INF fits in int32 and false values stay above
    # INF/2; the finish kernel cleans them up.
    pass


@triton.jit
def fw_finish(d_ptr, n, half, inf, BLOCK: tl.constexpr):
    # TODO: replace every entry >= half by exactly INF (unreachable pairs).
    pass


def solve(W, D, V):
    n = V * V
    BLOCK = 1024
    fw_copy[(triton.cdiv(n, BLOCK),)](W, D, n, BLOCK=BLOCK)

    BM, BN = 8, 128
    grid = (triton.cdiv(V, BN), triton.cdiv(V, BM))
    for k in range(V):
        fw_step[grid](D, V, k, BM=BM, BN=BN, num_warps=4)

    fw_finish[(triton.cdiv(n, BLOCK),)](D, n, INF // 2, INF, BLOCK=BLOCK)
