Implement single-head **causal** (decoder-style) scaled dot-product attention. Given a query matrix `Q`, a key matrix `K` and a value matrix `V`, each `S × d` and row-major, compute the `S × d` matrix `output` where row `i` is the softmax-weighted average of the value rows `0..i`:

`output[i][:] = Σ_{j ≤ i} w[i][j] · V[j][:]`, with `w[i][j] = exp(s[i][j] − m_i) / Σ_{j' ≤ i} exp(s[i][j'] − m_i)`, `s[i][j] = (Q[i] · K[j]) / √d` and `m_i = max_{j ≤ i} s[i][j]`.

Position `i` may look at itself and at everything before it, and at nothing after it: the key `j = i` is included, the key `j = i + 1` is not. (This is the mask used to train and run language models: token `i` must not see the tokens that come after it.) Row 0 therefore returns exactly `V[0]`.

The scores can be large (the tests include magnitudes around 100, and a test in which the *future* keys have by far the largest scores), so a numerically stable softmax is required, and the maximum is over the visible keys only. Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.
- All matrices are dense, row-major, with no padding: element `(i, c)` of `Q` is `Q[i * d + c]`.

## Constraints
- 1 ≤ S ≤ 16,384
- 1 ≤ d ≤ 128
- Performance is measured with S = 8192, d = 64 and with S = 4097, d = 128
