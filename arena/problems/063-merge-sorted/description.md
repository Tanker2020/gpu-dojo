Write a program that **merges two sorted arrays**. `A` has `n` floats and `B` has `m` floats, each sorted in non-decreasing order. Write the `n + m` elements of both arrays, sorted in non-decreasing order, to `out`.

Either array can be empty (`n = 0` or `m = 0`; the corresponding pointer is then not dereferenced), duplicates are allowed, and equal values are interchangeable (the output is just a sorted list of floats, so it is compared exactly). The values are finite and `-0.0` does not occur.

Merging is the building block of merge sort, of database joins and of combining sorted partial results. The serial algorithm (compare the two heads, emit the smaller) is inherently sequential, so the parallel version needs a way to give every thread an independent piece of the output: the **merge path** partition. That is the interesting part of this problem.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `n + m` floats and is uninitialized when `solve` is called; `A` and `B` must not be modified.
- Both inputs are sorted ascending; the output must be sorted ascending and contain exactly the elements of both inputs.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (a pointer to an empty array may be null).
## Constraints
- 0 ≤ n, m ≤ 40,000,000; 1 ≤ n + m ≤ 40,000,000
- finite floats, sorted non-decreasing, no -0.0
- Performance is measured with n = m = 16,000,000 and with n = 1,000,000, m = 31,000,000
