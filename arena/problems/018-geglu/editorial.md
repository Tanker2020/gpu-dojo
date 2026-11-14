## Overview
GeGLU multiplies a GELU-activated gate by a value stream. It has the same structure as SwiGLU (one `2N` buffer, two coalesced reads, one write); only the gate function changes, so the interesting detail is a robust `tanh`-form GELU at large `|a|` ([Puzzle 6](#/puzzles/p06_blocks) for the mapping).

## Approach 1: One thread per output
### Intuition
Thread `i` loads `a = input[i]` and `b = input[i + N]`, forms `u = 0.7978845608 * (a + 0.044715 * a^3)` and stores `0.5 * a * (1 + tanhf(u)) * b`. CUDA's `tanhf` saturates to +-1, so `|a| = 100` (where `u` is about 1e5) is fine. A hand-written `tanh` through `expf(2u)` overflows and produces NaN, which the extreme-magnitude test catches.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: one `tanhf` and about 10 FLOP per element; traffic `12 * N` bytes. Memory-bound, as for SwiGLU.
- For negative `a` the factor `1 + tanh(u)` is a difference of nearly equal numbers, but it is multiplied by a small `0.5 * a`, so the absolute error stays far below the tolerance.

## Performance on your GPU
```perf-table
```
N = 16,000,000 moves 192 MB (beyond the L2). Measured: 0.305 ms, 629 GB/s, essentially identical to SwiGLU: the extra `tanhf` costs nothing because the kernel waits on memory anyway. Hence `perf` is off.

## Common mistakes
- **Using the `erf` form** of GELU: differs slightly from the tanh approximation; *Wrong Answer* where the tolerance is tight (mid-range `|a|`).
- **Hand-rolled tanh from `expf`**: NaN at large `|a|`. *Wrong Answer*.
- **Wrong half offset** (`input[i + N/2]` or `input[N + i]` with `N` replaced by `2N`): out-of-bounds read or wrong data. *Memory Error* or *Wrong Answer*.
- **Missing guard**: writes past `out`. *Wrong Answer* (canary).
- **Forgetting `b`**: returns plain GELU of the gate. *Wrong Answer*.

## Going further
GeGLU is used in T5 v1.1 and Gemma. Compare it with SwiGLU, and with the ungated GELU problem. Production kernels fuse the gate into the up-projection's epilogue, and often use a `tanh` approximation implemented with fast hardware instructions.
