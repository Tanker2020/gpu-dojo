Write a program that reverses an array **in place**. Given `N` floats in `data`, rearrange them so that the new `data[i]` equals the old `data[N - 1 - i]` for every `0 ≤ i < N`.

The array lives in GPU memory and `solve` receives a device pointer. The same buffer is both input and output, so think about which thread reads and writes what: two threads that touch the same element without coordination are a bug.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- The reversal is in place: `data` is the only array. Allocating a temporary device buffer is allowed but costs time and memory.
- The output is compared exactly.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ data[i] ≤ 1000.0
- Performance is measured with N = 25,000,000
