Write a program that computes the **integral image** (summed-area table) of an `H × W` image of floats, stored row-major (pixel `(y, x)` is at `in[y * W + x]`). Every output pixel is the inclusive sum of the rectangle between the top-left corner and itself:

`out[y][x] = sum over y' in [0, y] and x' in [0, x] of in[y'][x']`

This is a 2D inclusive prefix sum. Integral images are used for box filters, Haar-feature detectors and fast rectangle queries (any rectangle sum is four lookups). Results are compared with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`; all test inputs are non-negative, so there is no cancellation and a sensible float scan stays well within it.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `H·W` floats and is uninitialized when `solve` is called; `in` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ H, W ≤ 16,384; H · W ≤ 20,000,000
- 0.0 ≤ in ≤ 1000.0
- Performance is measured with a 4096 × 4096 image and with a 1024 × 16384 image
