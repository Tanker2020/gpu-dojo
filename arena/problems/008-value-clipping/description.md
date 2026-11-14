Write a program that clamps every element of an array to a range. Given `N` floats `x` and bounds `lo ≤ hi`, compute `out[i] = min(max(x[i], lo), hi)`: values below `lo` become `lo`, values above `hi` become `hi`, everything else is unchanged.

Clamping is the building block of ReLU6, gradient clipping and saturating arithmetic.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- `lo` and `hi` are plain `float` arguments of `solve`. The output is compared exactly.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ x[i] ≤ 1000.0, -1000.0 ≤ lo ≤ hi ≤ 1000.0
- Performance is measured with N = 25,000,000
