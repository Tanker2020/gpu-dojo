Write a program that performs a **scatter-add**: for every `i` in `[0, N)`, add `val[i]` to `out[idx[i]]`.

`idx` holds `N` indices in `[0, M)`, `val` holds `N` floats and `out` holds `M` floats. `out` is an **in/out** array: it already contains values when `solve` is called, and every update adds to what is there (`out[j] = out[j]_initial + sum of val[i] over all i with idx[i] = j`). Several updates may target the same `j`, and you cannot know in advance how many: the distribution can be uniform, or one bin can receive most of the updates.

Scatter-add is the backward pass of an embedding lookup, the core of graph aggregation (message passing), of histograms with weights and of sparse gradient accumulation. It is the problem where **atomics** and **contention** decide everything. The order in which float additions happen is not specified, so the result is compared with a tolerance that scales with the size of the numbers added into each bin: `|got − expected| ≤ 2·10⁻⁶ · (|initial| + sum of |val|) + 10⁻⁶` per bin, against a double-precision reference.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` is read and written; `idx` and `val` must not be modified. The updates need not be applied in any particular order.
- Every `idx[i]` satisfies `0 ≤ idx[i] < M`.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 64,000,000; 1 ≤ M ≤ 16,000,000
- -1.0 ≤ val ≤ 1.0 in most tests, -1000 ≤ out (initial) ≤ 1000
- Performance is measured with N = 32,000,000 and M = 1,000,000 (uniform), M = 4,096 (uniform) and M = 1,000,000 with 90% of the updates going into 8 bins
