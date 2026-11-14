Write a program that **gathers** values from a source array by index: `out[i] = src[idx[i]]` for every `0 ≤ i < N`. `src` has `M` floats and `idx` has `N` ints. Indices are arbitrary (unsorted, with repeats) but always valid. Gather is the memory-access pattern behind embedding lookups, permutations and sparse formats, and the first problem where the read addresses depend on data.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `src` and `idx` must not be modified. Every element of `out` must be written.
- Values are copied, so the result is compared exactly.
## Constraints
- 1 ≤ M ≤ 100,000,000
- 1 ≤ N ≤ 100,000,000
- 0 ≤ idx[i] < M
- Performance is measured with M = N = 25,000,000 (uniformly random indices)
