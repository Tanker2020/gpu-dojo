Write a program that **sorts `N` unsigned 32-bit integers** in ascending order. `input` holds the keys; write the same keys, sorted, to `output`.

Sorting integers is the case where a GPU can beat every comparison-based algorithm, because the keys have a *digit structure*: a **radix sort** never compares two keys, it distributes them by one digit at a time. It is the algorithm behind the fastest GPU sorts (CUB, Thrust, and the sort inside most databases and graphics pipelines). Doing it well means combining three things you already know separately: a histogram, a prefix sum, and a scatter that must not reorder equal keys.

The keys can be anything in `[0, 4294967295]`: uniformly random, already sorted, all equal, only two distinct values, or so skewed that almost every key lands in the same bucket of whatever digit you look at. The output is compared **exactly**; since the keys are plain integers, equal keys are indistinguishable and the sorted array is unique.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed, and so is any library sort.
- `input` must not be modified. `output` is uninitialized when `solve` is called and holds `N` keys when it returns.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- The data is not assumed to be random: tests include sorted, reverse sorted, all-equal and heavily skewed key sets, so a scheme with fixed-size buckets or a fixed number of keys per bucket will overflow or lose keys.

## Constraints
- 1 ≤ N ≤ 50,000,000
- 0 ≤ input[i] ≤ 4,294,967,295 (full 32-bit range)
- Performance is measured with N = 50,000,000 (uniformly random keys, and keys where 90% are equal)
