## Overview
Interleaving is a pure data movement: two coalesced reads become one packed write. The only decision is the thread mapping: one thread per *input pair* (writes two adjacent floats) or one thread per *output element* (picks `a` or `b` by parity). The access patterns are all coalesced either way, and the kernel is limited by DRAM bandwidth. See [Puzzle 2](#/puzzles/p02_zip) for the same zipping idea on small arrays.

## Approach 1: One thread per output element
### Intuition
Thread `j < 2N` computes `i = j / 2` and writes `out[j] = (j % 2 == 0) ? a[i] : b[i]`. The branch is a select; neighbouring threads read the *same* input element for even and odd `j` (served by the cache), and the stores are perfectly coalesced.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `2N` threads, `16 * N` bytes of DRAM traffic, no arithmetic. Each input float is requested by two threads, but the second request hits in L1.

## Approach 2: One thread per pair with a `float2` store
### Intuition
Thread `i` reads `a[i]` and `b[i]` and writes both as one 8-byte `float2`. Half as many threads, each store instruction twice as wide, nothing wasted. Reinterpreting `out` as `float2*` is legal because `cudaMalloc` memory is 256-byte aligned.

### Implementation
```include cuda/solution.cu
```

### Complexity
- `N` threads, `16 * N` bytes of traffic. Same bandwidth bound.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 400 MB, far above the 48 MB L2. Measured here: the `float2` kernel takes 0.660 ms (606 GB/s against a ~672 GB/s peak) and the per-output-element kernel 0.659 ms (607 GB/s). Both are bandwidth-bound and within a few percent of each other, so this problem is not performance-graded.

## Common mistakes
- **Forgetting `out` has `2N` elements**: launching `N` threads for a per-output mapping fills only half of it. *Wrong Answer*.
- **Swapped order** (`out[2i] = b[i]`): *Wrong Answer* on the first example.
- **Wrong guard**: `if (i < 2 * N)` in the per-pair mapping writes out of bounds. *Wrong Answer* or *Memory Error*.
- **Misaligned vector store**: casting `out + 1` (or any odd offset) to `float2*` is undefined; here the buffer start is aligned, so the cast is fine.
- **32-bit overflow** of `2 * i` for very large `N`: not reachable under the constraints; use `long long` if you extend them.

## Going further
Interleaving and its inverse (de-interleaving, or "split") convert between structure-of-arrays and array-of-structures layouts. GPU code prefers structure-of-arrays for coalescing, and interleaved formats (RGBA, complex numbers, `float4` points) appear at I/O boundaries. See Image Flip and Pairwise Distance for kernels that read interleaved data directly.
