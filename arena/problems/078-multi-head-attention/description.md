Implement multi-head scaled dot-product attention for a batch of padded sequences. The tensors `Q`, `K`, `V` and `output` have shape `B × H × S × d` (batch, heads, sequence length, head dimension), row-major, so element `(b, h, i, c)` is at index `((b·H + h)·S + i)·d + c`. Every `(b, h)` pair is an independent single-head attention problem: queries of head `h` only see the keys and values of head `h` of the same sequence `b`.

Sequences have different real lengths; `lens[b]` (with `1 ≤ lens[b] ≤ S`) is the number of valid positions of sequence `b`, and the positions `lens[b] .. S−1` of its `K` and `V` are padding that must be ignored. For every query `i` (every position `0 .. S−1`, padding positions included) of sequence `b` and head `h`:

`output[b][h][i][:] = Σ_{j < lens[b]} w[j] · V[b][h][j][:]`, with `w[j] = exp(s[j] − m) / Σ_{j' < lens[b]} exp(s[j'] − m)`, `s[j] = (Q[b][h][i] · K[b][h][j]) / √d` and `m = max_{j < lens[b]} s[j]`.

Note that `lens` has one entry per *batch element*, not per head, and that the masking applies to the keys only (the query rows beyond `lens[b]` are computed like any other). Scores can be large (the tests include magnitudes around 100), so the softmax must be numerically stable. Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written, including the rows of padding queries.
- `lens` is a device pointer to `B` ints.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.

## Constraints
- 1 ≤ B ≤ 64, 1 ≤ H ≤ 64, 1 ≤ S ≤ 4,096, 1 ≤ d ≤ 128, B · H · S · d ≤ 134,217,728
- 1 ≤ lens[b] ≤ S
- Performance is measured with (B, H, S, d) = (2, 16, 2048, 64) and (16, 16, 256, 64)
