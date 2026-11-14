Write a program that adds two vectors element by element. Given arrays `A` and `B`, each with `N` floats, compute `C[i] = A[i] + B[i]` for every `0 ≤ i < N`.

All three arrays live in GPU memory; `solve` receives device pointers. You choose the kernel and the launch configuration. This is the "hello world" of GPU programming and the template for every elementwise problem that follows.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `A` and `B` are inputs and must not be modified. Every element of `C` must be written.
- Do all the computation on the GPU; copying data to the host to add it there is against the spirit of the platform.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ A[i], B[i] ≤ 1000.0
- Performance is measured with N = 25,000,000
