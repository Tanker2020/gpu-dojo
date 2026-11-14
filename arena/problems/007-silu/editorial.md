## Overview
SiLU is `x * sigmoid(x)`: sigmoid's stability issue appears again, now multiplied by `x`. One thread per element ([Puzzle 6](#/puzzles/p06_blocks)).

## Approach 1: One thread per element
### Intuition
Thread `i` computes `x / (1 + expf(-x))`. For large positive `x` the denominator tends to 1 and the result tends to `x`; for large negative `x`, `expf(-x)` becomes infinity and `x / inf` is `-0`, the right limit. Forming `x * e^x / (1 + e^x)` instead gives `inf / inf = NaN` for `x > 88.7`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity about `5 / 8` FLOP per byte. This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.320 ms, 626 GB/s against a ~672 GB/s peak. One exponential and one division per element are hidden behind the memory traffic. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **`x * exp(x) / (1 + exp(x))`**: overflows for large positive `x`, NaN. *Wrong Answer* on the extreme-magnitude test.
- **Forgetting the multiplication by `x`** (returning sigmoid): *Wrong Answer* on the first example.
- **Using `exp(x)` instead of `exp(-x)`**: a different function. *Wrong Answer*.

## Going further
SiLU was introduced as Swish and is used in EfficientNet, LLaMA-style FFNs (SwiGLU) and diffusion models. A fused `silu(x1) * x2` is exactly the SwiGLU kernel. See sigmoid, GELU and SwiGLU.
