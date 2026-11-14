"""Selective state-space scan (Mamba core, no gate).

u, delta, y are float32 (batch, seq, dim); Bm, Cm are (batch, seq, nstate);
A is (dim, nstate) with A <= 0; Dskip is (dim,). All row-major:

  h_t[s] = exp(delta_t * A[d][s]) * h_{t-1}[s] + delta_t * Bm_t[s] * u_t
  y_t    = sum_s Cm_t[s] * h_t[s] + Dskip[d] * u_t,   h_{-1} = 0.

Rules: the answer must be computed by @triton.jit kernels that you launch;
no torch operation may compute the scan on the host.
"""
import triton
import triton.language as tl


@triton.jit
def scan_kernel(u_ptr, delta_ptr, a_ptr, bm_ptr, cm_ptr, dskip_ptr, y_ptr,
                batch, seq, dim, nstate, BP: tl.constexpr):
    # TODO: one program per (batch, channel). Load that channel's nstate decay
    # row, then walk t in order updating h[s] = exp(delta*A)*h[s] +
    # delta*Bm[s]*u and writing y = sum_s Cm[s]*h[s] + Dskip*u.
    pass


def solve(u, delta, A, Bm, Cm, Dskip, y, batch, seq, dim, nstate):
    BP = max(16, triton.next_power_of_2(nstate))
    scan_kernel[(batch * dim,)](u, delta, A, Bm, Cm, Dskip, y,
                                batch, seq, dim, nstate, BP=BP)
