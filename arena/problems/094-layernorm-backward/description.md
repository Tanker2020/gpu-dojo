Write the **backward pass of layer normalization**: given the gradient of the loss with respect to the layer's output, compute the gradients with respect to its input `x` and its two parameters `gamma` and `beta`.

The forward pass normalizes every row of the `N × D` input `x` (row-major, element `(i, j)` is `x[i * D + j]`) over its `D` features:

- `mean = (1/D) Σⱼ x[i][j]`, `var = (1/D) Σⱼ (x[i][j] - mean)²` (the biased variance, divided by `D`),
- `rstd = 1 / sqrt(var + eps)`, `xhat[i][j] = (x[i][j] - mean) · rstd`,
- `y[i][j] = gamma[j] · xhat[i][j] + beta[j]`.

You are given `dy`, the gradient of the loss with respect to `y` (same shape as `x`), plus `x`, `gamma` and `eps`; you recompute `mean`, `var` and `rstd` from `x`. Write, with `g[j] = dy[i][j] · gamma[j]` for the row `i`:

- `dx[i][j] = rstd · ( g[j] - mean_j(g) - xhat[i][j] · mean_j(g · xhat) )`, where `mean_j` is the average over the `D` elements of the row,
- `dgamma[j] = Σᵢ dy[i][j] · xhat[i][j]` (a sum over the `N` rows),
- `dbeta[j] = Σᵢ dy[i][j]`.

These are the exact derivatives of the forward pass (the reference was checked against central finite differences of the forward pass during development). The three outputs are checked **independently**, element by element, against a double-precision reference with an absolute tolerance of `5e-3` plus a relative tolerance of `1e-3`; a kernel that gets `dx` right and `dgamma` wrong fails.

Two reductions with different shapes make this hard. `dx` needs two reductions *along a row* (and two more for the forward statistics), so a warp or block per row is natural. `dgamma` and `dbeta` reduce *along the columns*, over all `N` rows, into only `D` outputs: a thread per column leaves most of the GPU idle, and an atomic per element serializes on `D` addresses. Numerics matter too: rows can have variance 0 (`eps` then keeps `rstd` finite and `xhat` is 0), variance comparable to `eps`, or a huge mean compared with the standard deviation (where `E[x²] - mean²` has no correct digits in float).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `dy`, `x` and `gamma` must not be modified. `dx`, `dgamma` and `dbeta` are uninitialized when `solve` is called; you must write all of them (including `dgamma` and `dbeta` when `N = 1`).
- You must compute the row statistics yourself (mean, variance, `rstd`) from `x` and `eps`; they are not passed in. Use the biased variance and `rstd = 1/sqrt(var + eps)` exactly as above.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned. Floating-point sums may be done in any order (atomic additions are fine), within the tolerance.

## Constraints
- 1 ≤ N ≤ 1,000,000; 1 ≤ D ≤ 4,096; N · D ≤ 150,000,000
- `eps` is 1e-5 or 1e-3 in the tests (always > 0); |x| ≤ 1100, |dy| ≤ 6 in the tests
- Performance is measured with N = 65,536, D = 1,024; N = 200,000, D = 256; and N = 500,000, D = 64
