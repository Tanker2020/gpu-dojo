Write a program that applies the **rectified linear unit** to an array. Given `N` floats `x`, compute `out[i] = max(x[i], 0)` for every `0 ≤ i < N`: negative values become zero and everything else passes through unchanged.

ReLU is the most common activation function in neural networks and the simplest elementwise kernel with a non-trivial function.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- The inputs contain no NaN or infinity. The output is compared exactly (the value `-0.0` counts as equal to `+0.0`).

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ x[i] ≤ 1000.0
- Performance is measured with N = 25,000,000
