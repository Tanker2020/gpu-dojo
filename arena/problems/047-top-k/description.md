Given an array `input` of `N` floats and an integer `k`, find the `k` largest elements. Write them to `values` in **descending order**, and write to `indices` the position in `input` of each of those values (`input[indices[i]] == values[i]`).

Ties: if several elements share the same value, the `values` array is still uniquely defined (a value appears as often as it is among the top `k`), but which of the equal elements you report in `indices` is up to you. Any set of distinct indices that is consistent with `values` is accepted. `values` is compared exactly. The input contains no NaN.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `values` holds `k` floats and `indices` holds `k` ints; both are *uninitialized* when `solve` is called.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine. Do not leak memory on every call.

## Constraints
- 1 ≤ k ≤ 64
- k ≤ N ≤ 50,000,000
- The input contains finite floats (duplicates allowed)
- Performance is measured with N = 32,000,000 and k = 64
