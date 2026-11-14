Write a program for the operation that sits between two transformer layers: **add the residual, then RMS-normalize**, fused into one pass over the data. In a pre-norm transformer every layer does `hidden = hidden + sublayer_output` and feeds `rmsnorm(hidden)` to the next sublayer. Doing the add and the normalization as separate kernels sends the intermediate through DRAM an extra time; production inference engines fuse them.

`x` and `residual` are `M × N` matrices (row-major, element `(r, j)` at `[r·N + j]`); `weight` has `N` entries. For every row `r`:

`sum_out[r][j] = x[r][j] + residual[r][j]`  (a float addition)
`out[r][j] = sum_out[r][j] · rsqrt( (1/N) Σ_k sum_out[r][k]² + eps ) · weight[j]`

Both outputs must be written: `sum_out` is the updated residual stream (it is used by the next block, so the add cannot be skipped), `out` is the normalized, weighted activation. `sum_out` is compared tightly (`1e-6`), `out` with `atol = 1e-5`, `rtol = 2e-4` against a reference that accumulates the sum of squares in double precision.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- None of the five arrays alias. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (a row start is 16-byte aligned only if `N` is a multiple of 4).

## Constraints
- 1 ≤ M, 1 ≤ N ≤ 1,048,576, M · N ≤ 100,000,000
- -5000.0 ≤ x, residual ≤ 5000.0; 0.5 ≤ weight ≤ 1.5; 0 ≤ eps ≤ 1 (eps = 0 only for rows whose sum is not all zeros)
- Performance is measured with 16384 × 4096 and 2048 × 32768
