Write a program that interleaves two arrays. Given float arrays `a` and `b` of `N` elements each, produce an array `out` of `2N` elements with

`out[2i] = a[i]` and `out[2i + 1] = b[i]` for every `0 ≤ i < N`,

so that the result reads `a[0], b[0], a[1], b[1], ...`. This is the "array of structures" packing of two channels (for example, the real and imaginary parts of a complex signal, or two coordinates of a point list).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `a` and `b` are inputs and must not be modified. Every element of `out` (all `2N` of them) must be written.
- The output is compared exactly.

## Constraints
- 1 ≤ N ≤ 50,000,000
- -1000.0 ≤ a[i], b[i] ≤ 1000.0
- Performance is measured with N = 25,000,000
