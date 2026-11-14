Write a program that runs **T iterations of the Jacobi method** for the 2D heat (Laplace) equation on an `H × W` grid of floats, stored row-major (cell `(y, x)` is at `grid[y * W + x]`).

In one iteration every **interior** cell (`1 ≤ y ≤ H−2`, `1 ≤ x ≤ W−2`) is replaced by the average of its four neighbours, all read from the grid as it was **before** the iteration:

`new[y][x] = 0.25 · (old[y−1][x] + old[y+1][x] + old[y][x−1] + old[y][x+1])`

Cells on the outer border (`y = 0`, `y = H−1`, `x = 0` or `x = W−1`) are fixed boundary conditions and never change. Grids without interior cells (`H < 3` or `W < 3`) therefore do not change at all, and `T = 0` returns the input.

`in` holds the starting grid and must not be modified; write the grid after `T` iterations (borders included) to `out`. Stencil codes like this one are bandwidth-bound, so the interesting question is how to avoid streaming the whole grid through DRAM once per iteration. Results are compared with a double-precision reference with absolute tolerance `1e-3` plus relative tolerance `1e-4`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `H·W` floats and is uninitialized when `solve` is called; `in` must not be modified, so you need scratch space (`cudaMalloc`) for the second grid. Its cost counts toward your runtime.
- The result must end up in `out` whether `T` is odd or even.
- All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ H, W ≤ 8,192; H · W ≤ 20,000,000
- 0 ≤ T ≤ 1,000
- 0.0 ≤ in ≤ 100.0
- Performance is measured with a 4096 × 4096 grid and T = 64, and with a 1024 × 1024 grid and T = 400
