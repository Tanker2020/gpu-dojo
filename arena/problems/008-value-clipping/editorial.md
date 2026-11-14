## Overview
Clipping is two comparisons per element, so the kernel is the standard one-thread-per-element map ([Puzzle 6](#/puzzles/p06_blocks)). Two scalar arguments instead of one, nothing else is new.

## Approach 1: One thread per element
### Intuition
Thread `i` loads `x[i]`, raises it to `lo` if it is lower, lowers it to `hi` if it is higher, and stores the result. `fmaxf` then `fminf` is two instructions; since `lo ≤ hi`, either order gives the same answer.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity `2 / 8` comparisons per byte. This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.320 ms, 625 GB/s against a ~672 GB/s peak. Two min/max instructions per element are free next to the memory traffic. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Swapped bounds** (using `lo` as the upper limit): *Wrong Answer* on every example.
- **Clamping to the wrong side only** (only lower or only upper): *Wrong Answer*, caught by the first example.
- **Strict versus non-strict comparison** has no visible effect here (a value equal to a bound maps to itself), but `lo = hi` must still work: the `lo = hi` test checks it.

## Going further
Gradient clipping in training, `ReLU6 = clip(x, 0, 6)`, HDR tone mapping and quantization clamps all use this operation, again fused into neighbouring kernels. See ReLU and quantize-int8.
