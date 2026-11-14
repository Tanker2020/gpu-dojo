Write a program that builds a **histogram**: given `N` integers `input[i]`, each in `[0, B)`, compute `hist[v]` = the number of indices `i` with `input[i] == v`, for every bin `v` in `[0, B)`. `hist` has `B` ints; the counts are exact integers.

The bins can be hit very unevenly: with uniform data every bin receives about `N/B` elements, but with skewed data a single bin can receive most of the input (and the tests include one where *every* element is the same value). Many threads then update the same counter at the same moment, so the updates must be atomic, and the speed of the whole kernel depends on where the counters live.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `hist` is *uninitialized* when `solve` is called; every one of its `B` ints must be written (including bins that receive no elements, which must be 0).
- All input values are in `[0, B)`; you do not need to handle out-of-range values.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.
- All device pointers are at least 16-byte aligned (so `int4` loads of `input` are safe).
## Constraints
- 1 ≤ N ≤ 100,000,000
- 1 ≤ B ≤ 1024
- 0 ≤ input[i] < B
- Performance is measured with N = 64,000,000 (once with B = 256 and uniform data, once with B = 1024 and 87% of the elements in a single bin); the runtime reported is the geometric mean of the two
