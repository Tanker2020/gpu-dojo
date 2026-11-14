Write a program that applies the **leaky rectified linear unit**. Given `N` floats `x` and a slope `alpha`, compute `out[i] = x[i]` if `x[i] > 0`, otherwise `out[i] = alpha * x[i]`.

Unlike ReLU, negative inputs are not cut to zero but scaled down, so some gradient still flows through. `alpha` is passed by value from the host.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- `alpha` is a plain `float` argument of `solve`, not a device pointer.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ x[i] ≤ 1000.0
- 0.0 ≤ alpha ≤ 1.0
- Performance is measured with N = 25,000,000
