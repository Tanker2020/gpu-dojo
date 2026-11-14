## Overview
Sigmoid maps one-to-one onto threads ([Puzzle 6](#/puzzles/p06_blocks)), so the structure is the same as every elementwise kernel. The point of this problem is *numerical stability*: which algebraically equal formula survives the whole float range?

## Approach 1: One thread per element
### Intuition
Thread `i` computes `1 / (1 + expf(-x))`. For large positive `x`, `expf(-x)` underflows towards 0 and the result is 1. For large negative `x`, `expf(-x)` overflows to infinity (beyond about 88.7), but `1 / (1 + inf)` is exactly 0, which is the correct limit. The equivalent form `e^x / (1 + e^x)` is *not* safe: for `x > 88.7` it is `inf / inf = NaN`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity about `4 / 8` FLOP per byte (one exponential, one add, one divide). This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.320 ms, 625 GB/s against a ~672 GB/s peak. The exponential and the division run on the special-function unit, but 66 SMs have far more throughput than the memory can feed, so the kernel is still bandwidth-bound. Using `__expf` instead of `expf` makes no measurable difference. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **`exp(x) / (1 + exp(x))`**: overflows for `x > 88.7` and returns NaN. *Wrong Answer* on the extreme-magnitude test.
- **Using the double-precision `exp`** on a float: correct but slow on a consumer GPU (FP64 is 1/64 rate); on this memory-bound kernel it may still pass, but it is the wrong habit.
- **Integer division** (`1 / (1 + ...)` with all-int operands): always 0. *Wrong Answer*.

## Going further
Sigmoid gates LSTMs and GRUs and is the output of binary classifiers; its cousin SiLU = `x * sigmoid(x)` is the activation of most modern LLMs. Frameworks use the identical stable formula, often with the fast `__expf` intrinsic. See SiLU and GELU.
