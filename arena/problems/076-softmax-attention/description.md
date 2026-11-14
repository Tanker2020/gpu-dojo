Implement single-head scaled dot-product attention. Given a query matrix `Q` (`M × d`), a key matrix `K` (`N × d`) and a value matrix `V` (`N × d`), all row-major, compute the `M × d` matrix

`output = softmax(Q Kᵀ / √d) · V`

where the softmax is taken over each row of the `M × N` score matrix `S = Q Kᵀ / √d`; that is, for query `i` the weights are `w[i][j] = exp(S[i][j] − max_j S[i][j]) / Σ_j' exp(S[i][j'] − max_j S[i][j'])` and `output[i][:] = Σ_j w[i][j] · V[j][:]`.

The scores can be large (the tests include magnitudes around 100), so a numerically stable softmax is required. For long sequences the `M × N` score matrix is large; writing it to memory and reading it back dominates the runtime of the simplest solution, which is the reason this problem exists.

Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large benchmark test).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine.
- All matrices are dense, row-major, with no padding: element `(i, c)` of `Q` is `Q[i * d + c]`.

## Constraints
- 1 ≤ M, N ≤ 16,384
- 1 ≤ d ≤ 128
- Performance is measured with M = N = 8192 and d = 64
