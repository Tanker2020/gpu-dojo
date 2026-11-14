Write a program that computes the **inclusive prefix sum** (inclusive scan) of an array of `N` 32-bit floats:

`output[i] = input[0] + input[1] + ... + input[i]`  for every `i` in `[0, N)`.

The array is large (tens of millions of elements). A single thread block cannot do the job efficiently, and blocks cannot synchronize inside a kernel, so you need a *multi-block scan*: work out the sum of everything that comes before each block's tile and add it in.

Floating-point addition is not associative, so a parallel scan returns slightly different last bits than the sequential loop. Each output is therefore compared with the exact prefix sum `P[i]` (computed in double precision) with a tolerance that scales with the data seen so far:

`|output[i] − P[i]| ≤ 1e-5 · (|input[0]| + ... + |input[i]|) + 1e-4`.

Any reasonable tree-shaped scan satisfies this by a wide margin.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned (so `float4` loads and stores at multiples of 4 elements are safe).
## Constraints
- 1 ≤ N ≤ 50,000,000
- -1000.0 ≤ input[i] ≤ 1000.0 in the tests
- Performance is measured with N = 40,000,000
