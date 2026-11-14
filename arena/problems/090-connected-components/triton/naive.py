# This naive version is slower because the flatten phase uses 64-wide blocks
# instead of the solution's 1024-wide blocks and always runs a generous fixed
# 64 pointer-jumping passes instead of stopping at log2(V) + 4. Every pass then
# becomes 16 times more small programs, which cannot keep the SMs busy.
import math
import triton
import triton.language as tl

BLOCK = 1024
JUMP = 64
PASSES = 64


@triton.jit
def cc_init(labels_ptr, V, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    tl.store(labels_ptr + offs, offs, mask=m)


@triton.jit
def _find_root(parent, x, m):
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
    safe = offs % V
    done = ~m
    act = m
    while tl.max(tl.where(act, 1, 0)) > 0:
        hic = tl.where(act, hi, safe)
        cmp = tl.where(act, hi, 0)
        val = tl.where(act, lo, 0)
        old = tl.atomic_cas(parent + hic, cmp, val)
        ok = act & (old == cmp)
        done = done | ok
        act = ~done
        hi = tl.where(ok, hi, old)
        hi = _find_root(parent, hi, act)
        lo2 = tl.minimum(lo, hi)
        hi2 = tl.maximum(lo, hi)
        lo = tl.where(act, lo2, lo)
        hi = tl.where(act, hi2, hi)


@triton.jit
def cc_flatten_serial(parent, V, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    p = tl.load(parent + offs, mask=m, other=0)
    g = tl.load(parent + p, mask=m, other=0)
    tl.store(parent + offs, tl.minimum(p, g), mask=m)


def solve(eu, ev, labels, V, E):
    cc_init[(triton.cdiv(V, BLOCK),)](labels, V, BLOCK=BLOCK)
    if E > 0:
        cc_hook[(triton.cdiv(E, BLOCK),)](eu, ev, labels, V, E, BLOCK=BLOCK)
        passes = PASSES
        for _ in range(passes):
            cc_flatten_serial[(triton.cdiv(V, JUMP),)](labels, V, BLOCK=JUMP)
