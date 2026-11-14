Write a program that applies a **causal depthwise 1-D convolution** to a batch of multi-channel sequences. This is the short convolution at the front of Mamba-style and other modern sequence models: each channel is filtered by its own tiny filter of `K` taps (typically 4), looking only at the past.

`x` and `y` are `batch × C × L` arrays (element `(b, c, t)` at `[(b·C + c)·L + t]`). `w` is `C × K` (taps of channel `c` at `w[c·K ... c·K + K - 1]`) and `bias` has `C` entries. For every `(b, c, t)`:

`y[b][c][t] = bias[c] + Σ_{j=0}^{K-1} w[c][j] · x[b][c][t − (K − 1) + j]`

where `x[b][c][t'] = 0` for `t' < 0` (zero padding on the left, nothing on the right: the output has the same length as the input and never looks at the future). The last tap `w[c][K-1]` multiplies the current sample, the first tap the oldest one. Channels never mix and neither do batch entries.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x`, `w`, `bias` and `y` do not alias. All device pointers are at least 16-byte aligned.
- Results are compared with a double-precision reference (`atol = 1e-4`, `rtol = 1e-4`).

## Constraints
- 1 ≤ batch, C ≤ 65,535; 1 ≤ L; 1 ≤ K ≤ 16; batch · C · L ≤ 100,000,000
- -1.0 ≤ x, w, bias ≤ 1.0
- Performance is measured with (batch, C, L, K) = (8, 1024, 4096, 4) and (2, 2048, 16384, 16)
