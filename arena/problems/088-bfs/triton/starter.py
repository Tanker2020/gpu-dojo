"""Breadth-first search over a directed graph in CSR form.

row_ptr is int32 (V+1,), col_idx is int32 (E,), dist is int32 (V,) and starts
uninitialized. V, E and source are Python ints. dist[v] must be the minimum
number of edges on a path source -> v, dist[source] = 0 and dist[v] = -1 when v
is unreachable. Self-loops, duplicate edges, isolated vertices and unreachable
regions all occur; row_ptr and col_idx must not be modified.

Rules: the answer must be computed by @triton.jit kernels that you launch; no
torch operation may write dist. Triton has no grid-wide barrier, so BFS levels
have to be separated by kernel launches (or by tl.debug_barrier inside one
program). The host may not read a device value back, so keep the frontier size
on the device and launch a fixed number of levels.
"""
import torch
import triton
import triton.language as tl

SENT = 1 << 30          # unvisited marker, turned into -1 by the finish kernel
SMALL = 65536           # frontier size a single program expands internally


@triton.jit
def bfs_init(dist_ptr, q_ptr, state_ptr, V, source, sent, BLOCK: tl.constexpr):
    # TODO: write dist[v] = sent for every v (dist[source] = 0), put source in
    # q[0], and set the state scalars [level, head, qend, next_head, pending,
    # counter] to [0, 0, 1, 1, 0, 1].
    pass


@triton.jit
def bfs_small(row_ptr, col_idx, dist_ptr, q_ptr, state_ptr, V,
              SMALL: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: one program expands level after level while the frontier size is in
    # (0, SMALL]. Claim each unvisited neighbour u with
    # tl.atomic_min(dist_ptr + u, level + 1); only the lane that sees an old
    # value above level + 1 wins and appends u at q[atomic_add(counter, 1)].
    # tl.debug_barrier() between levels; update head/qend/level locally.
    pass


@triton.jit
def bfs_big(row_ptr, col_idx, dist_ptr, q_ptr, state_ptr, V,
            SMALL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, nprog):
    # TODO: multi-program version of exactly ONE level when qend-head > SMALL.
    # Program p handles the groups of BM frontier vertices p, p+nprog, ...;
    # each group scans up to BN edges per vertex with a masked tl.load of
    # col_idx, claims with tl.atomic_min and appends at q[atomic_add(counter, 1)].
    # Signal the next small call by setting state[4] = 1.
    pass


@triton.jit
def bfs_finish(dist_ptr, V, sent, BLOCK: tl.constexpr):
    # TODO: replace every entry >= sent by -1 (unreachable).
    pass


def solve(row_ptr, col_idx, dist, V, E, source):
    BLOCK = 1024
    q = torch.empty(V, dtype=torch.int32, device=dist.device)
    state = torch.empty(8, dtype=torch.int32, device=dist.device)
    bfs_init[(triton.cdiv(V, BLOCK),)](dist, q, state, V, source, SENT, BLOCK=BLOCK)

    grid_big = min(8192, max(1, triton.cdiv(V, 8)))
    max_outer = V // (SMALL + 1) + 8
    for _ in range(max_outer):
        bfs_small[(1,)](row_ptr, col_idx, dist, q, state, V,
                        SMALL=SMALL, BLOCK=BLOCK, num_warps=8)
        bfs_big[(grid_big,)](row_ptr, col_idx, dist, q, state, V,
                             SMALL=SMALL, BM=8, BN=32, nprog=grid_big, num_warps=4)

    bfs_finish[(triton.cdiv(V, BLOCK),)](dist, V, SENT, BLOCK=BLOCK)
