Write a program that **filters** an array: keep only the elements that are strictly positive and pack them at the start of the output **in their original order**.

`input` has `N` floats. Let `k` be the number of indices `i` with `input[i] > 0`. Then `out[0..k)` must contain those elements in increasing order of `i`, and `*count` must be `k`. The elements `out[k..N)` are not checked: write anything there or leave it alone. Note that `0.0` and `-0.0` are *not* positive and are dropped.

This is the *stream compaction* primitive behind filtering, removing padding tokens, culling invisible particles and building sparse index lists. The hard part is that the output position of an element depends on how many elements before it were kept, so it needs a scan.

`out` has room for all `N` elements; `count` is a single `int` on the device. Both are uninitialized when `solve` is called.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out[0..k)` is compared exactly (the kept values are copied, not computed) and `*count` must equal `k`; `input` must not be modified.
- The order of the kept elements must be the order in the input. A solution that hands out positions with a global `atomicAdd` produces the right set in the wrong order.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 50,000,000
- The input contains finite floats (duplicates, zeros and negative zeros are possible)
- Performance is measured with N = 40,000,000 (about half kept, and about 1 in 64 kept)
