"""Selective state-space scan (Mamba core, no gate).

u, delta, y are float32 (batch, seq, dim); Bm, Cm are (batch, seq, nstate);
A is (dim, nstate) with A <= 0; Dskip is (dim,). All row-major:

  h_t[s] = exp(delta_t * A[d][s]) * h_{t-1}[s] + delta_t * Bm_t[s] * u_t
  y_t    = sum_s Cm_t[s] * h_t[s] + Dskip[d] * u_t,   h_{-1} = 0.

One program owns one (batch, channel) pair: it keeps the nstate-wide state in
registers and walks the sequence in order, which is exactly the recurrence and
keeps the state vector in vector lanes. nstate <= 64, so padding it to 16/32/64
lanes is cheap.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch operation may compute the scan on the host.
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch", "seq", "dim", "nstate"])
def scan_kernel(u_ptr, delta_ptr, a_ptr, bm_ptr, cm_ptr, dskip_ptr, y_ptr,
                batch, seq, dim, nstate, BP: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim
    s = tl.arange(0, BP)
    sm = s < nstate
    A = tl.load(a_ptr + d.to(tl.int64) * nstate + s, mask=sm, other=0.0)
    skip = tl.load(dskip_ptr + d)
    h = tl.zeros((BP,), tl.float32)
    for t in range(0, seq):
        i = (b.to(tl.int64) * seq + t) * dim + d
        j = (b.to(tl.int64) * seq + t) * nstate
        dl = tl.load(delta_ptr + i)
        uu = tl.load(u_ptr + i)
        bm = tl.load(bm_ptr + j + s, mask=sm, other=0.0)
        cm = tl.load(cm_ptr + j + s, mask=sm, other=0.0)
        h = tl.exp(dl * A) * h + dl * bm * uu
        yv = tl.sum(tl.where(sm, cm * h, 0.0), axis=0) + skip * uu
        tl.store(y_ptr + i, yv)


def solve(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate):
    BP = max(16, triton.next_power_of_2(nstate))
    scan_kernel[(batch * dim,)](u, delta, A, Bm, Cm, Dskip, y,
                                batch, seq, dim, nstate, BP=BP)
