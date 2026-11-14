## Overview
Evaluating a polynomial per element is cheap *if* you use Horner's rule: `D` fused multiply-adds, one load and one store per element. The textbook sum of `c[k] * x^k` with `powf` is mathematically equal, yet each `powf` costs dozens of instructions and it turns a memory-bound kernel compute-bound ([Puzzle 6](#/puzzles/p06_blocks) for the mapping).

## Approach 1: Sum of powers with powf
### Intuition
Thread `i` accumulates `c[k] * powf(x, k)` for every `k`. Simple and accurate enough, but about 32 `powf` calls per element.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work: `D` `powf` evaluations (each a `log2`/`exp2` pair plus corrections, tens of instructions) per element: roughly 1000-2000 instructions for `D = 32`. Compute-bound.

## Approach 2: Horner's rule
### Intuition
`r = c[D-1]; for k = D-2 .. 0: r = r * x + c[k]` (as `fmaf`). The coefficients are the same for all threads, so they are staged once per block in shared memory (a broadcast read). Fewer operations also means *less* rounding error than computing each power separately.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `D` FMAs per element, `2D` FLOP; traffic `8 * N` bytes. Intensity `2D / 8 = 8` FLOP/byte at `D = 32`, still below the ~60 needed to be compute-bound here.

## Performance on your GPU
```perf-table
```
N = 25,000,000, D = 32. Measured: Horner 0.374 ms (535 GB/s, 4279 GFLOP/s) against 2.155 ms for the `powf` version, 5.8x slower. The Horner kernel is at memory speed even though it does 64 FLOP per element.

## Common mistakes
- **Reversed coefficient order** (treating `coeffs[0]` as the leading term): *Wrong Answer* on any non-palindromic polynomial (the examples catch it).
- **Off-by-one in the degree** (`D` coefficients means degree `D - 1`): *Wrong Answer*.
- **`pow(x, k)` in a loop with integer `k` and negative `x`**: fine in CUDA's `powf`, but `exp(k * log(x))` returns NaN for `x < 0`.
- **Initial value `r = 0` then looping `k = D-1 .. 0`** works; starting from `c[D]` reads out of bounds. *Memory Error*.
- **Missing guard**: *Wrong Answer* (canary).

## Going further
Real math libraries evaluate `exp`, `sin` and `erf` as polynomial approximations evaluated by Horner (or Estrin's scheme, which exposes more instruction-level parallelism). Staging coefficients in constant memory is the next step when they are compile-time data.
