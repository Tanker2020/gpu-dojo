## Overview
SwiGLU is a two-input elementwise map: `silu(a) * b` where `a` and `b` are the halves of one `2N` buffer. Nothing is shared between elements, so the kernel is the same one-thread-per-element pattern as [Puzzle 6](#/puzzles/p06_blocks); the points to get right are the offset of the second half (`i + N`) and a numerically safe SiLU.

## Approach 1: One thread per output
### Intuition
Thread `i` loads the gate `input[i]` and the value `input[i + N]` (two coalesced streams), computes `a / (1 + expf(-a)) * b` and stores `out[i]`. The form `a / (1 + e^-a)` is safe at both ends: for a very negative `a`, `expf(-a)` overflows to `inf` and `a / inf = -0`, which is correct; for `a = +100`, `expf(-100)` underflows harmlessly. The textbook `e^a / (1 + e^a)` overflows to `inf / inf = NaN` for `a` above about 88.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` evaluations of one `expf` and a few multiplies. Traffic: `12 * N` bytes (two loads and one store of 4 bytes). About 12 FLOP per 12 bytes, far below the roughly 60 FLOP per byte this GPU needs to become compute-bound, so the kernel is memory-bound.

## Performance on your GPU
```perf-table
```
The benchmark (N = 16,000,000) moves 192 MB, well beyond the 48 MB L2. Measured here: 0.304 ms, about 631 GB/s against a ~672 GB/s peak, so the kernel runs at memory speed and there is no optimization gap (`perf` is off for this problem).

## Common mistakes
- **Using offset `N/2`** or interleaving the halves (`input[2*i]`, `input[2*i+1]`): reads the wrong data. *Wrong Answer* on the examples.
- **Swapping the roles** (`silu(b) * a`): *Wrong Answer*.
- **Unstable sigmoid** (`exp(a) / (1 + exp(a))`): NaN for `a = 100`. *Wrong Answer* on the extreme-magnitude test.
- **Missing guard** `i < N`: the last block writes past `out`. *Wrong Answer* (canary) or *Memory Error*.
- **`int` overflow in indexing**: `i + N` is safe up to `2N = 100M`; use `size_t` only if you compute `2 * i`-style offsets in larger problems.

## Going further
SwiGLU (Shazeer 2020) is the gated feed-forward of LLaMA, Mistral and PaLM. In production the gate and the value come from one fused GEMM and the gating is fused into that GEMM's epilogue, so no separate pass is made. See GeGLU for the GELU-gated variant and SiLU for the ungated activation.
