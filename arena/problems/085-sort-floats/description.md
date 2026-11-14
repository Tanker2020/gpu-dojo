Write a program that **sorts `N` single-precision floats** in ascending order. `input` holds the values; write the same values, sorted, to `output`.

This is the radix sort problem with a twist that bites everyone once: floats are not integers. The obvious trick, reinterpreting the 32 bits as an unsigned integer and sorting those, gives the wrong order, so you need to know *how* the IEEE-754 format is laid out (sign, exponent, mantissa) and how to turn it into a sortable key. Any algorithm is allowed (a bitonic network, a merge sort, a radix sort on transformed keys, ...); the best ones do very few passes over the data.

**What the values can be.** Any finite float, including negative numbers, **denormals** (subnormal numbers, the tiny values below `1.17549435e-38`), and both zeros. Positive and negative infinity (`+inf`, `-inf`) may also appear. NaN never appears.

**The rule for `-0.0` and `+0.0`.** The two zeros compare equal (`-0.0 == +0.0` is true), so in the sorted output they may come in **any order relative to each other**. The output must still contain *exactly* the values that the input contained: the number of `-0.0` values and the number of `+0.0` values must be preserved bit for bit (an implementation that turns every `-0.0` into `+0.0` is wrong).

**How the output is checked.** A custom checker verifies that the output is non-decreasing (`output[i] <= output[i+1]`, where equal floats may be in any order) and that its multiset of 32-bit patterns equals the input's. There is no tolerance: every value must be reproduced exactly.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed, and so is any library sort.
- `input` must not be modified. `output` is uninitialized when `solve` is called and holds `N` floats when it returns.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- The values `+inf` and `-inf` can be in the input, so do not use `+inf` as a "not a real element" marker without thinking about it.

## Constraints
- 1 ≤ N ≤ 33,554,432 (2^25)
- every input value is a finite float or `+-inf`; no NaN
- Performance is measured with N = 16,777,216 and N = 25,000,000
