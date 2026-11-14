Write a program that copies a matrix. Given a row-major `M × N` matrix `input`, write an identical matrix to `output`: `output[i][j] = input[i][j]`.

It sounds trivial, and it is a useful baseline: the speed of a copy is the speed of the memory system, the number every other bandwidth-bound kernel (transpose, elementwise ops, image filters) is measured against. The test shapes include odd and non-square sizes, so your thread-to-element mapping has to be exactly right.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed. (`cudaMemcpy` from the CUDA runtime is allowed, but note that it copies the buffer as a whole, not a 2D pattern.)
- `input` must not be modified. Every element of `output` must be written.

## Constraints
- 1 ≤ M, N ≤ 10,000
- -1000.0 ≤ input[i][j] ≤ 1000.0
- Performance is measured with M = 4096, N = 6144
