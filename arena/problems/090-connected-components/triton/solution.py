"""Connected components of an undirected graph given as an edge list.

eu and ev are int32 (E,) and must not be modified; labels is int32 (V,) and
starts uninitialized. Every label must be written. The edge list may contain
self-loops and duplicate edges, E may be 0, and vertices with no edge are
components of their own. Only the partition matters: labels may be any
relabelling, so the smallest vertex of each component (the union-find root) is
used.

This is the ECL-CC style union-find: parent[v] = v initially, every edge hooks
the larger of its two roots under the smaller one with tl.atomic_cas(parent +
hi, hi, lo). If the CAS loses, the root was hooked by someone else, so the
loser walks up from the new parent and retries; hooks always point to a
strictly smaller vertex, so no cycle can form and the surviving root is the
smallest vertex of the component. Finds use path halving with volatile loads
(atomically updated parent entries must not be served from a stale L1 line).

One hooking kernel is enough: every edge is processed exactly once, and a
successful CAS merges the two components. A parent chain can still be long
(for example the path 0-1-2-... processed in order), so a fixed number of
pointer-jumping passes (parent[v] = parent[parent[v]] over ALL vertices,
log2(V) + 4 passes) shortens every chain geometrically until every label is the
root. The host never reads a device value back.
"""
import math
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def cc_init(labels_ptr, V, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    tl.store(labels_ptr + offs, offs, mask=m)


@triton.jit
def _find_root(parent, x, m):
    # Walk up with path halving: parent[x] = grandparent. Every write is an
    # ancestor of x, and parent[y] < y always, so this cannot create a cycle.
    # volatile=True: another block may hook x with an atomicCAS, and a stale L1
    # read would make this loop miss the update (the caller's CAS would retry,
    # but the walk itself must see new parents to terminate).
    p = tl.load(parent + x, mask=m, other=0, volatile=True)
    act = m & (p != x)
    while tl.max(tl.where(act, 1, 0)) > 0:
        g = tl.load(parent + p, mask=m, other=0, volatile=True)
        tl.store(parent + x, g, mask=m & (g != p))
        x = tl.where(act, g, x)
        p = tl.load(parent + x, mask=m, other=0, volatile=True)
        act = m & (p != x)
    return x


@triton.jit
def cc_hook(eu_ptr, ev_ptr, parent, V, E, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < E
    a = tl.load(eu_ptr + offs, mask=m, other=0)
    b = tl.load(ev_ptr + offs, mask=m, other=0)
    ra = _find_root(parent, a, m)
    rb = _find_root(parent, b, m)
    lo = tl.minimum(ra, rb)
    hi = tl.maximum(ra, rb)
    # Target for lanes that are finished: their own edge slot modulo V. A CAS
    # with cmp = val = 0 either fails or rewrites the 0 that is already there,
    # so it is a no-op; lanes of one program use distinct addresses.
    safe = offs % V
    done = ~m
    act = m
    while tl.max(tl.where(act, 1, 0)) > 0:
        # tl.atomic_cas has no mask argument, so inactive lanes are redirected
        # to `safe` with cmp = val = 0 (a guaranteed no-op, see above).
        hic = tl.where(act, hi, safe)
        cmp = tl.where(act, hi, 0)
        val = tl.where(act, lo, 0)
        old = tl.atomic_cas(parent + hic, cmp, val)
        ok = act & (old == cmp)          # CAS succeeded: hi was still a root
        done = done | ok
        act = ~done
        hi = tl.where(ok, hi, old)       # failed: old is hi's new parent
        hi = _find_root(parent, hi, act)
        lo2 = tl.minimum(lo, hi)         # keep lo < hi for the next attempt
        hi2 = tl.maximum(lo, hi)
        lo = tl.where(act, lo2, lo)
        hi = tl.where(act, hi2, hi)


@triton.jit
def cc_jump(parent, V, BLOCK: tl.constexpr):
    # parent[v] = parent[parent[v]] over every vertex. This pass only shortens
    # chains, and the writes of one pass are independent (one lane per index).
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    p = tl.load(parent + offs, mask=m, other=0)
    g = tl.load(parent + p, mask=m, other=0)
    tl.store(parent + offs, tl.minimum(p, g), mask=m)


def solve(eu, ev, labels, V, E):
    cc_init[(triton.cdiv(V, BLOCK),)](labels, V, BLOCK=BLOCK)
    if E > 0:
        cc_hook[(triton.cdiv(E, BLOCK),)](eu, ev, labels, V, E, BLOCK=BLOCK)
        # A chain can be V long; each pass halves it, so log2(V) + 4 passes
        # leave every vertex pointing straight at its root.
        passes = int(math.log2(max(V, 2))) + 4
        for _ in range(passes):
            cc_jump[(triton.cdiv(V, BLOCK),)](labels, V, BLOCK=BLOCK)
