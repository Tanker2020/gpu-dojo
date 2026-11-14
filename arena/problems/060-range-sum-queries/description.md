Write a program that answers **range-sum queries**. Given an array `A` of `N` floats and `Q` queries `(L[q], R[q])`, compute for each query the sum of `A[L[q]], A[L[q]+1], ..., A[R[q]]` (both ends **inclusive**) and store it in `out[q]`.

If `L[q] > R[q]` the range is **empty** and the answer is `0`. Indices satisfy `0 ≤ L[q], R[q] < N`.

`A` holds **integer values** (stored as floats) with `|A[i]| ≤ 2`, and `N ≤ 16,000,000`, so every partial sum of the whole array has magnitude below `2²⁴` and float arithmetic is exact: any correct method gives bit-identical answers, and the output is compared exactly. (With arbitrary floats, subtracting two large prefix sums to get a small range sum would lose precision; the editorial discusses it.)

This is the textbook use of a prefix sum: pay one pass over the array so that every later query costs two lookups, however long its range is.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `Q` floats and is uninitialized when `solve` is called; `A`, `L` and `R` must not be modified.
- An empty range (`L[q] > R[q]`) must produce exactly `0`.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 16,000,000; 1 ≤ Q ≤ 2,000,000
- A[i] is an integer in [-2, 2]; partial sums stay below 2^24 in magnitude
- 0 ≤ L[q], R[q] < N (L may exceed R)
- Performance is measured with N = 16M and Q = 4096 queries of arbitrary length, and with N = 16M and Q = 1,000,000 short queries
