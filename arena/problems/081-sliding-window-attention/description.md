Implement **causal sliding-window attention** (as used by Mistral and Longformer-style models). There are `H` independent heads, each with a query, key and value matrix of shape `S × d`; `Q`, `K`, `V` and `output` are `H × S × d` row-major, so element `(h, i, c)` is at `(h·S + i)·d + c`.

Query `i` attends to the `W` most recent positions, **itself included**: the keys `j` with `max(0, i − W + 1) ≤ j ≤ i`. That is exactly `min(i + 1, W)` keys; nothing after `i` and nothing more than `W − 1` positions before `i`. With `W = 1` a query sees only itself (so `output = V`), and with `W ≥ S` the window never cuts anything off and the operator is ordinary causal attention. For every head `h` and position `i`, with `lo = max(0, i − W + 1)`:

`output[h][i][:] = Σ_{j = lo..i} w[j] · V[h][j][:]`, `w[j] = exp(s[j] − m) / Σ_{j' = lo..i} exp(s[j'] − m)`, `s[j] = (Q[h][i] · K[h][j]) / √d`, `m = max_{j = lo..i} s[j]`.

Scores can be large (the tests include magnitudes around 100), so the softmax must be numerically stable. Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.
- The window `W` is a runtime value and can be larger than `S`.

## Constraints
- 1 ≤ H ≤ 64, 1 ≤ S ≤ 16,384, 1 ≤ d ≤ 128, H · S · d ≤ 134,217,728
- 1 ≤ W ≤ 1,000,000
- Performance is measured with (H, S, d, W) = (8, 16384, 64, 512) and (8, 8192, 128, 128)
