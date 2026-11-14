Write the core of a **Mamba-style selective state-space layer**: a linear recurrence over the sequence whose coefficients depend on the input ("selective"), followed by a read-out.

There are `batch` independent sequences of length `seq`; every position has `dim` channels and every channel keeps `nstate` hidden numbers. All arrays are `float`, row-major:

| array | shape | meaning |
|---|---|---|
| `u`, `delta`, `y` | `batch × seq × dim` | input, step size (always positive), output; element `(b, t, d)` is at `(b*seq + t)*dim + d` |
| `Bm`, `Cm` | `batch × seq × nstate` | input and output projections of the state, element `(b, t, s)` at `(b*seq + t)*nstate + s` |
| `A` | `dim × nstate` | per-channel decay rates, all `≤ 0`, element `(d, s)` at `d*nstate + s` |
| `Dskip` | `dim` | skip weight per channel |

For every batch `b`, channel `d` and state `s`, walk along `t = 0, 1, ..., seq-1` starting from `h = 0`:

- `h[b][d][s] ← exp(delta[b][t][d] · A[d][s]) · h[b][d][s] + delta[b][t][d] · Bm[b][t][s] · u[b][t][d]`
- after the update of all `nstate` states at step `t`: `y[b][t][d] = Σₛ Cm[b][t][s] · h[b][d][s] + Dskip[d] · u[b][t][d]`

So each (channel, state) pair is a first-order linear recurrence along the sequence whose decay `exp(delta·A)` and input term change at every step, and the output sums the states of a channel. There is no gate and no softplus: `delta` is already the positive step size. The recurrence must run **in order along `t`**: the answer at position `t` depends on everything before it, and the tests include inputs where the state remembers hundreds or thousands of steps (decay close to 1), so dropping or mis-combining information across parts of the sequence shows up. The batch, channel, state and sequence sizes are different from each other in the tests, so a mixed-up index shows up too.

Your output is compared with a double-precision reference using an absolute tolerance of `1e-3` plus a relative tolerance of `1e-3` per element (the tolerance was chosen by measuring the error of float implementations: about two orders of magnitude of headroom).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `u`, `delta`, `A`, `Bm`, `Cm` and `Dskip` must not be modified; every element of `y` must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- Use `float` arithmetic (the state may be kept in registers); any association of the sums that stays within the tolerance is fine. `exp` may be computed with `expf`, `exp2f` or `__expf`.

## Constraints
- 1 ≤ batch ≤ 64; 1 ≤ seq ≤ 262,144; 1 ≤ dim ≤ 8,192; 1 ≤ nstate ≤ 64; batch · seq · dim ≤ 70,000,000
- `A[d][s]` ≤ 0; 0 < `delta` ≤ 2; |u| ≤ 50; `Bm`, `Cm`, `Dskip` are standard normal in the tests
- Performance is measured with (batch, seq, dim, nstate) = (8, 2,048, 2,048, 16), (1, 262,144, 256, 16) and (2, 32,768, 1,024, 16)
