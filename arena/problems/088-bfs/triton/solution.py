"""Breadth-first search over a directed graph in CSR form.

row_ptr is int32 (V+1,), col_idx is int32 (E,), dist is int32 (V,) and starts
uninitialized. V, E and source are Python ints. dist[v] must be the minimum
number of edges on a path source -> v, dist[source] = 0 and dist[v] = -1 when v
is unreachable. Self-loops, duplicate edges, isolated vertices and unreachable
regions all occur; row_ptr and col_idx must not be modified.

Triton has no grid-wide barrier, so BFS levels are separated by kernel launches.
Small frontiers are expanded level after level inside ONE program that uses
tl.debug_barrier between levels (far cheaper than a launch when the frontier is
tiny); as soon as the frontier is larger than SMALL, a multi-program kernel
expands exactly one level per launch. The host never reads a device value: the
frontier size stays on the device and the BFS runs under a fixed, provably
sufficient number of outer iterations.

The frontier is a contiguous range q[head:qend] of a queue that only ever grows:
the enqueue counter is monotonic, never reset, so an append is simply q[slot]
where slot = atomic_add(counter, 1). A vertex is claimed with
tl.atomic_min(dist + u, level + 1): only the lane that sees an old value above
level + 1 wins and appends u, so every vertex enters exactly once.

State layout (int32 scalars in `state`):
  0: level, 1: head, 2: qend, 3: next_head, 4: pending, 5: enqueue counter.
"""
import torch
import triton
import triton.language as tl

SENT = 1 << 30          # "unvisited"; larger than any real distance, turned into -1 at the end
SMALL = 65536           # largest frontier one program expands internally, level after level


@triton.jit
def bfs_init(dist_ptr, q_ptr, state_ptr, V, source, sent, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    # dist[source] = 0, everything else starts at the sentinel.
    tl.store(dist_ptr + offs, tl.where(offs == source, 0, sent), mask=m)
    # Every program writes the same scalars, so whoever arrives last writes the same value.
    tl.store(q_ptr, source)
    tl.store(state_ptr + 0, 0)     # level
    tl.store(state_ptr + 1, 0)     # frontier starts at 0
    tl.store(state_ptr + 2, 1)     # one vertex enqueued
    tl.store(state_ptr + 3, 1)     # next frontier will also start after that one
    tl.store(state_ptr + 4, 0)     # no big level pending
    tl.store(state_ptr + 5, 1)     # monotonic enqueue counter


@triton.jit
def bfs_small(row_ptr, col_idx, dist_ptr, q_ptr, state_ptr, V,
              SMALL: tl.constexpr, BLOCK: tl.constexpr):
    # One program expands level after level while the frontier stays <= SMALL.
    level = tl.load(state_ptr + 0)
    head = tl.load(state_ptr + 1)
    nhead = tl.load(state_ptr + 3)
    pend = tl.load(state_ptr + 4)
    # Atomic read: the counter is only ever changed by atomics (by this or by a
    # previous kernel), so read it from the same coherent path.
    total = tl.atomic_add(state_ptr + 5, 0)

    # If the big kernel expanded one level, adopt its frontier and advance the level.
    adv = pend != 0
    head = tl.where(adv, nhead, head)
    level = level + tl.where(adv, 1, 0)
    tl.store(state_ptr + 0, level)
    tl.store(state_ptr + 1, head)
    tl.store(state_ptr + 3, total)
    tl.store(state_ptr + 4, 0)
    tl.debug_barrier()

    lanes = tl.arange(0, BLOCK)
    size = total - head
    while (size > 0) & (size <= SMALL):
        level_end = total
        acc = tl.zeros((BLOCK,), tl.int32)
        h = head
        while h < level_end:
            pos = h + lanes
            valid = pos < level_end
            v = tl.load(q_ptr + pos, mask=valid, other=0, volatile=True)
            begin = tl.load(row_ptr + v, mask=valid, other=0)
            deg = tl.load(row_ptr + v + 1, mask=valid, other=0) - begin
            maxdeg = tl.max(tl.where(valid, deg, 0))
            s = 0
            while s < maxdeg:
                em = valid & (s < deg)
                u = tl.load(col_idx + begin + s, mask=em, other=0)
                nl = level + 1
                old = tl.atomic_min(dist_ptr + u, nl, mask=em)
                win = em & (tl.where(em, old, nl) > nl)
                slot = tl.atomic_add(state_ptr + 5 + tl.zeros((BLOCK,), tl.int32), 1, mask=win)
                tl.store(q_ptr + slot, u, mask=win)
                acc += win.to(tl.int32)
                s += 1
            h += BLOCK
        tl.debug_barrier()
        # Every winner incremented the counter exactly once, so the new queue
        # end is level_end + (number of winners). No device read back and no
        # counter reset is needed.
        wins = tl.sum(acc)
        total = level_end + wins
        head = level_end
        level += 1
        tl.store(state_ptr + 3, total)
        size = total - head

    # Leave the state ready for the big kernel / the next small call.
    tl.store(state_ptr + 0, level)
    tl.store(state_ptr + 1, head)
    tl.store(state_ptr + 2, total)
    tl.store(state_ptr + 3, total)
    tl.store(state_ptr + 4, 0)


@triton.jit
def bfs_big(row_ptr, col_idx, dist_ptr, q_ptr, state_ptr, V,
            SMALL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, nprog):
    # Multi-program level: each group of BM frontier vertices scans up to BN of
    # its edges at a time, so a low-degree group costs one tile and a hub is
    # streamed with all BN lanes. Expands exactly one level when size > SMALL.
    pid = tl.program_id(0)
    level = tl.load(state_ptr + 0)
    head = tl.load(state_ptr + 1)
    qend = tl.load(state_ptr + 2)
    n = qend - head
    do = n > SMALL
    tl.store(state_ptr + 4, 1, mask=do)
    groups = tl.where(do, (n + BM - 1) // BM, 0)
    nl = level + 1

    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    g = pid
    while g < groups:
        pos = head + g * BM + rows
        valid = pos < qend
        v = tl.load(q_ptr + pos, mask=valid, other=0)
        begin = tl.load(row_ptr + v, mask=valid, other=0)
        deg = tl.load(row_ptr + v + 1, mask=valid, other=0) - begin
        maxdeg = tl.max(tl.where(valid, deg, 0))
        s = 0
        while s < maxdeg:
            em = valid[:, None] & (s + cols[None, :] < deg[:, None])
            u = tl.load(col_idx + begin[:, None] + s + cols[None, :], mask=em, other=0)
            old = tl.atomic_min(dist_ptr + u, nl, mask=em)
            win = em & (tl.where(em, old, nl) > nl)
            slot = tl.atomic_add(state_ptr + 5 + tl.zeros((BM, BN), tl.int32), 1, mask=win)
            tl.store(q_ptr + slot, u, mask=win)
            s += BN
        g += nprog


@triton.jit
def bfs_finish(dist_ptr, V, sent, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    d = tl.load(dist_ptr + offs, mask=m, other=0)
    tl.store(dist_ptr + offs, tl.where(d >= sent, -1, d), mask=m)


def solve(row_ptr, col_idx, dist, V, E, source):
    BLOCK = 1024
    q = torch.empty(V, dtype=torch.int32, device=dist.device)
    state = torch.empty(8, dtype=torch.int32, device=dist.device)
    bfs_init[(triton.cdiv(V, BLOCK),)](dist, q, state, V, source, SENT, BLOCK=BLOCK)

    grid_big = min(8192, max(1, triton.cdiv(V, 8)))
    # Every "big" level has more than SMALL vertices and levels are disjoint in
    # vertices, so there are at most V // (SMALL + 1) of them; +8 is for the
    # transitions between the small and the big regime.
    max_outer = V // (SMALL + 1) + 8
    for _ in range(max_outer):
        bfs_small[(1,)](row_ptr, col_idx, dist, q, state, V,
                        SMALL=SMALL, BLOCK=BLOCK, num_warps=8)
        bfs_big[(grid_big,)](row_ptr, col_idx, dist, q, state, V,
                             SMALL=SMALL, BM=8, BN=32, nprog=grid_big, num_warps=4)

    bfs_finish[(triton.cdiv(V, BLOCK),)](dist, V, SENT, BLOCK=BLOCK)
