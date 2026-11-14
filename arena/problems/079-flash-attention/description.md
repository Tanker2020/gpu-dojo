Implement the forward pass of **FlashAttention** for one attention head with head dimension fixed at `d = 64`. Given `Q`, `K`, `V` (each `S × 64`, row-major), compute for every row `i`

`output[i][:] = Σ_j w[i][j] · V[j][:]`, `w[i][j] = exp(s[i][j] − m_i) / Σ_{j'} exp(s[i][j'] − m_i)`, `s[i][j] = Q[i] · K[j] / 8` (`8 = √64`), `m_i = max_j s[i][j]`,

and the **log-sum-exp** of the row, which FlashAttention saves for its backward pass:

`lse[i] = ln Σ_{j'} exp(s[i][j'])` (natural logarithm; compute it as `m_i + ln Σ exp(s − m_i)`).

The sums and the maximum run over the *visible* keys: all `S` keys when `causal = 0`; only the keys `j ≤ i` (the query's own position included) when `causal = 1`.

**Memory rule.** The point of FlashAttention is that the `S × S` score matrix is never stored. The largest test uses `S = 65,536`, where that matrix would take 16 GiB, more than this GPU has: a solution that materializes all of it fails with a CUDA error. Scratch memory in the order of `S · 64` floats (or a bounded buffer of a few hundred MB that you reuse for chunks) is fine; anything that grows like `S²` is not. This is not enforced by a counter, only by the size of the test.

Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|` and `|lse − expected| ≤ 1e-3 + 1e-4 · |expected|`. The expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` and `lse` are *uninitialized*: every element must be written.
- All matrices are dense, row-major, with no padding: element `(i, c)` of `Q` is `Q[i * 64 + c]`.
- You may allocate scratch memory with `cudaMalloc` (see the memory rule); its cost counts toward your runtime.

## Constraints
- 1 ≤ S ≤ 65,536
- `causal` is 0 or 1
- Performance is measured with S = 16,384, for `causal = 0` and for `causal = 1`
