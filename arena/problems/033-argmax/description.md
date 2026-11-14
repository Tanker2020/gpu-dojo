Write a program that finds the **index of the maximum** of an array of `N` 32-bit floats and stores it in `output[0]`.

If the maximum value occurs more than once, return the **smallest** index among its occurrences. Values are compared as floats: `-0.0` and `+0.0` are equal (so with `[-0.0, 0.0]` the answer is 0). The inputs are finite (no `NaN`, no infinities), but they may all be negative, all equal, or contain a maximum that is repeated hundreds of thousands of times.

Because the result is an *index*, there is no tolerance: the answer must be exactly right. Finding the maximum *value* is a reduction with `max`; here the reduction carries the index along and must break ties deterministically, so the combine operator has to be written with care.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `output` points to **one** `int` and is *uninitialized* when `solve` is called: you must write it.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine.
- All device pointers are at least 16-byte aligned (so `float4` loads are safe).
## Constraints
- 1 ≤ N ≤ 50,000,000
- -1,000,000.0 ≤ input[i] ≤ 1,000,000.0 (finite)
- Performance is measured with N = 40,000,000
