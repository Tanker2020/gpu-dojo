Write a program that quantizes a matrix of floats to 8-bit integers, **one scale per row** (symmetric "absmax" quantization, the standard way of compressing weights and activations for int8 inference).

`X` is an `M × N` matrix in row-major layout (element `(r, j)` at `X[r * N + j]`). For every row `r`:

`scale[r] = max_j |X[r][j]| / 127`  (computed in `float` as `absmax / 127.0f`)
`Q[r][j] = clamp( round(X[r][j] / scale[r]), -127, 127 )`

`round` is **round half to even** (the IEEE default, `rintf`): 0.5 → 0, 1.5 → 2, 2.5 → 2, −2.5 → −2. A row of all zeros has `scale = 0` and `Q = 0` (never divide by it).

`scale` is compared with a relative tolerance of `1e-6`. `Q` is compared with a custom checker: your integer must lie within 0.5 of `X / scale` (up to float rounding noise, so computing `X * (127 / absmax)` is accepted when the value is a hair from a .5 boundary), and where `X / scale` is **exactly** a half-integer it must be the even neighbour.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `Q` and `scale` are outputs; you may allocate scratch memory with `cudaMalloc` (its cost counts toward your runtime). All device pointers are at least 16-byte aligned. Row `r` starts at `X + r * N`, which is 16-byte aligned only if `N` is a multiple of 4.
- Inputs contain no NaN or infinity; magnitudes are between `1e-20` and `1e20` (or exactly 0).

## Constraints
- 1 ≤ M, 1 ≤ N ≤ 1,048,576, M · N ≤ 100,000,000
- Performance is measured with 16384 × 4096 and 2048 × 32768
