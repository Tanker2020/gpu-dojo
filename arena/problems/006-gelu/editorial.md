## Overview
GELU is an elementwise map with a heavier function than ReLU: a cube, a `tanh`, a few multiplies. The mapping to threads is unchanged ([Puzzle 6](#/puzzles/p06_blocks)). The lesson is that even a function with a transcendental inside is still memory-bound at 25M elements.

## Approach 1: One thread per element
### Intuition
Thread `i` loads `x`, forms `u = sqrt(2/pi) * (x + 0.044715 * x^3)`, applies `tanhf` and stores `0.5 * x * (1 + tanh(u))`. CUDA's `tanhf` saturates correctly, so inputs of magnitude 100 (where `u` is about 1e5) give exactly +-1 and the result approaches `x` or 0. A hand-rolled `tanh` built from `expf(2u)` overflows to infinity for `u > 44` and returns NaN.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of a cheap function, span O(1). Traffic: `8 * N` bytes (one load, one store).
- Arithmetic intensity about `10 / 8` FLOP per byte. This GPU needs about 60 FLOP per byte to become compute-bound, so the kernel is *memory-bound*; the cost of the math is hidden behind the memory latency.
- Consecutive threads touch consecutive addresses, so every access is coalesced.
- For negative `x` of moderate size the term `1 + tanh(u)` suffers cancellation (it is a difference of nearly equal numbers), but the result is multiplied by a small `x * 0.5`, so the absolute error stays far below the tolerance.

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 200 MB (one 4-byte load and one 4-byte store per element), far more than the 48 MB L2, so the numbers measure DRAM. Measured here: 0.319 ms, 626 GB/s against a ~672 GB/s peak. Roughly 10 FLOP per element is still nowhere near enough to cover the 8 bytes of traffic, so the kernel stays bandwidth-bound. That is why this problem is not performance-graded: a straightforward kernel is already as fast as the memory system allows, and there is no optimization gap to teach.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Truncating block count** (`N / threads`): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Dropping the cubic term** (`tanh(c * x)`): a different function. *Wrong Answer* on the examples.
- **Wrong constant** (`sqrt(2*pi)` or `0.79` truncated): small but systematic error, *Wrong Answer* at larger |x|.
- **Hand-written tanh from `expf`**: overflows for large `u`, NaN. *Wrong Answer* on the extreme-magnitude test.
- **`pow(x, 3)` in double precision** works but is needlessly slow; `x * x * x` is exact enough.

## Going further
BERT and GPT-2 use this tanh form; many newer models prefer SiLU/SwiGLU. In production the activation is fused into the preceding GEMM's epilogue so it costs no extra memory pass. See SiLU, SwiGLU and GeGLU.
