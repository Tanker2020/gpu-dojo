## Overview
ReLU is an elementwise map with a trivial function, so the whole problem is the thread-to-element mapping you know from [Puzzle 1](#/puzzles/p01_map) and [Puzzle 6](#/puzzles/p06_blocks): one thread per element, a guard for the partial last block. Everything else is bandwidth.

## Approach 1: One thread per element
### Intuition
Thread `i` loads `x[i]`, replaces a negative value by zero and stores the result. There is no communication between threads and no data reuse, so each byte is touched exactly once.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity `1 / 8` comparison per byte. This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.325 ms, 616 GB/s against a ~672 GB/s peak. The kernel reaches roughly 90% of the DRAM peak: the compare-and-select costs nothing next to the memory traffic. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Computing `max` on the wrong side**: `v < 0 ? v : 0` returns the negative part instead of the positive one. *Wrong Answer* on the very first example.
- **Integer `max`/`abs` overloads**: calling `max(v, 0)` with an `int` literal can select an integer overload on some compilers and truncate; write `0.0f` or use `fmaxf`.

## Going further
ReLU is almost always *fused* into the producer, for example the epilogue of a GEMM or convolution, so the activation costs no extra memory pass at all. See Leaky ReLU, value clipping, SiLU and GELU for the smoother variants used in modern models.
