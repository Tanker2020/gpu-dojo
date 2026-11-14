## Overview
Leaky ReLU is ReLU with a second branch. As in [Puzzle 6](#/puzzles/p06_blocks), one thread per element; the new ingredient is a *float scalar argument* that is copied into the kernel's parameters at launch.

## Approach 1: One thread per element
### Intuition
Thread `i` loads `x[i]` and stores either `x[i]` or `alpha * x[i]`. The branch is a per-thread select, so there is no warp divergence cost: both outcomes are a single instruction.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity `1 / 8` multiply per byte. This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.326 ms, 614 GB/s against a ~672 GB/s peak. The extra multiply and select are invisible: the kernel runs at the same speed as plain ReLU. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Swapped branches** (scaling positive inputs by `alpha`): *Wrong Answer* on the first example.
- **Dropping `alpha`** (treating it like ReLU): *Wrong Answer* on the `alpha = 1` and `alpha = 0.01` tests.
- **Integer `alpha` parameter**: declaring `int alpha` truncates 0.1 to 0. *Wrong Answer*.

## Going further
Leaky ReLU, PReLU (a learned `alpha`) and ELU are the variants that avoid "dead" ReLU units. All of them are fused into neighbouring kernels in practice. See ReLU and value clipping.
