# This naive version is slower because its big-frontier phase gives each
# program ONE frontier vertex and walks that vertex's edges one at a time with
# scalar loads; the solution gives each program an 8-vertex group and streams
# 32 edges per tile. Small frontiers still use the compact device queue loop,
# but a huge frontier (the 4M-vertex and skewed benchmarks) pays the scalar
# edge walk.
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
def bfs_big(row_ptr, col_idx, dist_ptr, q_ptr, state_ptr, V, SMALL: tl.constexpr):
    # One program per potential frontier slot: scalar edge walk, no 8x32 tile.
    level = tl.load(state_ptr + 0)
    head = tl.load(state_ptr + 1)
    qend = tl.load(state_ptr + 2)
    n = qend - head
    do = n > SMALL
    tl.store(state_ptr + 4, 1, mask=do)
    nl = level + 1
    pos = head + tl.program_id(0)
    if pos < qend:
        v = tl.load(q_ptr + pos)
        e = tl.load(row_ptr + v)
        end = tl.load(row_ptr + v + 1)
        while e < end:
            u = tl.load(col_idx + e)
            e += 1
            old = tl.atomic_min(dist_ptr + u, nl)
            if old > nl:
                slot = tl.atomic_add(state_ptr + 5, 1)
                tl.store(q_ptr + slot, u)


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

    # Every "big" level has more than SMALL vertices and levels are disjoint in
    # vertices, so there are at most V // (SMALL + 1) of them; +8 is for the
    # transitions between the small and the big regime.
    max_outer = V // (SMALL + 1) + 8
    for _ in range(max_outer):
        bfs_small[(1,)](row_ptr, col_idx, dist, q, state, V,
                        SMALL=SMALL, BLOCK=BLOCK, num_warps=8)
        bfs_big[(V,)](row_ptr, col_idx, dist, q, state, V, SMALL=SMALL)

    bfs_finish[(triton.cdiv(V, BLOCK),)](dist, V, SENT, BLOCK=BLOCK)
