Write a program that sums an array of `N` 32-bit floats and stores the result in `output[0]`.

The array is large (up to tens of millions of elements), so one thread block cannot do the job efficiently, and blocks cannot synchronize with each other inside a kernel. You will need a *multi-block reduction*: partial results per block, combined afterwards. Because floating-point addition is not associative, the order in which you add the numbers changes the last bits of the result, so the answer is checked with a tolerance that scales with the data:

`|output[0] − S| ≤ 1e-5 · Σ|input[i]| + 1e-6`, where `S` is the exact sum (computed in double precision).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `output` points to **one** float and is *uninitialized* when `solve` is called: you must write it (for example with `cudaMemset` before accumulating atomically, or with a plain store from a final kernel).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. Free what you free-able, but note that a buffer allocated once (for example in a `static` variable) and reused across calls is fine.
- All device pointers are at least 16-byte aligned (so `float4` loads from `input` are safe).

## Constraints
- 1 ≤ N ≤ 50,000,000
- -0.5 ≤ input[i] ≤ 1.5 in the tests (the tolerance above holds for any finite values)
- Performance is measured with N = 40,000,000
