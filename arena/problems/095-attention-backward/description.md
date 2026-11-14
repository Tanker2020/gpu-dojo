Write the **backward pass of single-head attention**: given the gradient of the loss with respect to the attention output, compute the gradients with respect to the queries, the keys and the values.

The forward pass, with `Q` of shape `M × d`, `K` of shape `N × d` and `V` of shape `N × dv` (all row-major, element `(i, c)` of `Q` is `Q[i * d + c]`), is

- `S = scale · Q Kᵀ` (`M × N`) with `scale = 1 / sqrt(d)`,
- `P = softmax(S)` applied to every row of `S`,
- `O = P V` (`M × dv`).

There is no mask: every query sees all `N` keys. You are given `Q`, `K`, `V` and `dO`, the gradient of the loss with respect to `O` (shape `M × dv`). **`O` is not given**; you recompute whatever you need. Write

- `dV = Pᵀ dO` (`N × dv`),
- `dQ = scale · dS K` (`M × d`),
- `dK = scale · dSᵀ Q` (`N × d`),

where `dP = dO Vᵀ` (`M × N`) and `dS` is the gradient with respect to `S`: for every row `i`, `dS[i][j] = P[i][j] · (dP[i][j] − D[i])` with `D[i] = Σⱼ P[i][j] · dP[i][j]`. These are the exact derivatives of the forward pass (the reference was checked against central finite differences of the forward pass in double precision during development).

The three outputs are checked **independently**, element by element, against a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-3`; a kernel that gets `dV` and `dQ` right and `dK` wrong fails. `M`, `N`, `d` and `dv` differ from each other in most tests, so a transposed index or a swapped pair of operands shows up as a wrong answer. The scores can be large (a few hundred in the tests): `exp` of such a score overflows a `float`, so the softmax needs the usual row-maximum subtraction, in the forward recomputation as well.

The obvious solution stores `P` and `dS` (two `M × N` matrices) in global memory. The hard part of the problem is doing better: the benchmark has `M · N` up to 16.7 million, and the faster designs never write an `M × N` matrix.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `Q`, `K`, `V` and `dO` must not be modified. `dQ`, `dK` and `dV` are uninitialized when `solve` is called; you must write all of their elements.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned. Floating-point sums may be done in any order (atomic additions are fine) within the tolerance.
- Rows of `P` sum to 1 in exact arithmetic; use `float` arithmetic with a stable softmax (subtract the row maximum), as in the forward pass.

## Constraints
- 1 ≤ M ≤ 8,192; 1 ≤ N ≤ 8,192; 1 ≤ d ≤ 64; 1 ≤ dv ≤ 64
- |Q[i]|, |K[i]| ≤ 50 and |V[i]|, |dO[i]| ≤ 10 in the tests
- Performance is measured with (M, N, d, dv) = (4,096, 4,096, 64, 64), (2,048, 8,192, 64, 32) and (8,192, 1,024, 32, 64)
