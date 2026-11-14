Write a program that computes the **dot product** of two vectors `A` and `B` of `N` 32-bit floats and stores the result in `output[0]`:

`output[0] = sum over i of A[i] * B[i]`

The vectors are large (up to tens of millions of elements), so you need a *multi-block reduction*: every block produces a partial result and the partials are combined afterwards. Floating-point addition is not associative, so the order in which you add changes the last bits of the answer; the result is therefore checked with a tolerance that scales with the data:

`|output[0] − S| ≤ 1e-5 · Σ|A[i] · B[i]| + 1e-6`, where `S` is the exact dot product (computed in double precision).

The tolerance is loose enough for any reasonable summation tree (including atomics once per block) but it is not loose enough for a single float running total that receives tens of millions of additions.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `output` points to **one** float and is *uninitialized* when `solve` is called: you must write it (for example with `cudaMemset` before accumulating atomically, or with a plain store from a final kernel).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine.
- All device pointers are at least 16-byte aligned (so `float4` loads are safe).
## Constraints
- 1 ≤ N ≤ 50,000,000
- -1000.0 ≤ A[i], B[i] ≤ 1000.0 in the tests (the tolerance above holds for any finite values)
- Performance is measured with N = 40,000,000
