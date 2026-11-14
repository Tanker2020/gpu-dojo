Write a program that applies the **logistic sigmoid** to an array. Given `N` floats `x`, compute `out[i] = 1 / (1 + e^(-x[i]))` for every `0 ≤ i < N`. The result is always in `[0, 1]`.

The interesting part is not the mapping but the numerics: the inputs reach magnitudes of 100, where a careless formula overflows. Your output must be finite and correct everywhere.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- Inputs are finite. No output may be NaN or infinity. The result is compared with a tolerance (absolute 1e-5 plus relative 1e-4), so `expf` and the fast `__expf` are both acceptable.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -100.0 ≤ x[i] ≤ 100.0
- Performance is measured with N = 25,000,000
