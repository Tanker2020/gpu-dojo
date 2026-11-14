# This naive version is slower because it gives the program only FOUR state
# lanes at a time: an outer loop over nstate/4 groups runs four complete passes
# along the sequence, re-reading delta, u, Bm and Cm and doing a
# read-modify-write of y at every step. The solution keeps all nstate states in
# one vector and does a single sequential pass per (batch, channel).
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def zero_kernel(y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y_ptr + i.to(tl.int64), 0.0, mask=i < n)


@triton.jit(do_not_specialize=["batch", "seq", "dim", "nstate"])
def scan_naive_kernel(u_ptr, delta_ptr, a_ptr, bm_ptr, cm_ptr, dskip_ptr, y_ptr,
                      batch, seq, dim, nstate):
    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim
    lanes = tl.arange(0, 4)
    for s0 in range(0, nstate, 4):
        s = s0 + lanes
        sm = s < nstate
        A = tl.load(a_ptr + d.to(tl.int64) * nstate + s, mask=sm, other=0.0)
        h = tl.zeros((4,), tl.float32)
        for t in range(0, seq):
            i = (b.to(tl.int64) * seq + t) * dim + d
            j = (b.to(tl.int64) * seq + t) * nstate
            dl = tl.load(delta_ptr + i)
            uu = tl.load(u_ptr + i)
            bm = tl.load(bm_ptr + j + s, mask=sm, other=0.0)
            cm = tl.load(cm_ptr + j + s, mask=sm, other=0.0)
            h = tl.exp(dl * A) * h + dl * bm * uu
            yv = tl.load(y_ptr + i) + tl.sum(tl.where(sm, cm * h, 0.0), axis=0)
            tl.store(y_ptr + i, yv)


def solve(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate):
    n = batch * seq * dim
    BLOCK = 1024
    zero_kernel[(triton.cdiv(n, BLOCK),)](y, n, BLOCK=BLOCK)
    scan_naive_kernel[(batch * dim,)](u, delta, A, Bm, Cm, Dskip, y,
                                      batch, seq, dim, nstate)
    # The skip term is added once per (b,t,d) by a tiny fused pass.
    add_skip_kernel[(triton.cdiv(n, BLOCK),)](u, Dskip, y, batch, seq, dim, BLOCK=BLOCK)


@triton.jit(do_not_specialize=["batch", "seq", "dim"])
def add_skip_kernel(u_ptr, dskip_ptr, y_ptr, batch, seq, dim, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < batch * seq * dim
    d = off % dim
    yv = tl.load(y_ptr + off.to(tl.int64), mask=m, other=0.0)
    uu = tl.load(u_ptr + off.to(tl.int64), mask=m, other=0.0)
    sk = tl.load(dskip_ptr + d, mask=m, other=0.0)
    tl.store(y_ptr + off.to(tl.int64), yv + sk * uu, mask=m)
