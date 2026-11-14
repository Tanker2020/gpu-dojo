## Overview
A pre-norm transformer repeats `hidden = hidden + sublayer(rmsnorm(hidden))`. Between two sublayers the GPU has to do two things with the same data: add the previous sublayer's output to the residual stream, and normalize the result for the next sublayer. Written as two kernels this sends the sum through DRAM twice more than necessary; inference engines therefore ship a **fused add + RMSNorm** kernel, and this problem is that kernel.

Both outputs are needed: `sum_out` (the new residual stream, read again by the *next* block) and `out` (the normalized activation). The data flow per row is: read `x` and `residual`, add, accumulate `Σ sum²` while writing `sum_out`, reduce, then scale each `sum` by `rsqrt(mean + eps) · weight`. The row reduction is the same as in [RMS Norm](#/arena/rms-norm) ([Puzzle 14](#/puzzles/p14_row_sum)); the fusion is what is new. The kernel is memory-bound; the only way to make it faster is to move fewer bytes.

## Approach 1: two kernels (add, then RMSNorm)
### Intuition
Compose existing pieces: an elementwise add kernel that writes `sum_out`, then a standard RMSNorm kernel that reads `sum_out` and writes `out`.

### Implementation
```include cuda/naive.cu
```

### Complexity
The add moves 12 bytes per element (read 2, write 1); RMSNorm reads `sum_out` and writes `out`: 8 more (the second read inside the kernel comes from cache). Total 20 bytes per element against the 16 the problem requires (read `x`, read `residual`, write `sum_out`, write `out`): 25% more traffic and one more launch.

## Approach 2: one fused kernel, one block per row (the solution)
### Intuition
The block reads its row of `x` and `residual` (coalesced, `float4` when `N` is a multiple of 4), forms the sum in registers, stores `sum_out` immediately and accumulates the squares. A warp-shuffle reduction and a tiny shared array give the row's `rsqrt(mean + eps)`. Pass 2 re-reads the row of `sum_out` that this very block just wrote (it is in L1/L2) and writes `out = sum · factor · weight`. DRAM sees exactly the 16 required bytes per element.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(M·N)` work, 16 bytes per element. The row reduction costs `N/256 + log` steps per block. For very long rows (N = 32768, 128 KB per row) the re-read of the row is less reliably an L1 hit and the effective bandwidth drops from 600 to 430 GB/s; keeping the row in shared memory or registers (up to a few thousand elements) removes that.

## Performance on your GPU
```perf-table
```
`16384 × 4096` (1.07 GB moved by the fused kernel): the fused kernel takes 1.79 ms (599 GB/s, 89% of the DRAM peak); the two-kernel version 2.30 ms (1.31 times slower). `2048 × 32768`: 2.51 ms (427 GB/s) against 2.77 ms (1.11 times). The gap is smaller on the long rows because both versions are limited by cache re-reads there. Over both benchmarks the fused kernel earns gold and the unfused one silver.

## Common mistakes
- **Not writing `sum_out`** (computing the sum only inside the kernel): the next layer needs it. *Wrong Answer* (the output stays at the harness's fill pattern); I saw it for both the scalar and the `float4` path.
- **Normalizing `x` instead of `x + residual`** (accumulating the squares of the wrong array): *Wrong Answer*, the first example.
- **`eps` forgotten or the mean not taken** (`rsqrt(Σ)` instead of `rsqrt(Σ/N + eps)`): *Wrong Answer*; `eps` is only visible when the sums of squares are small, so the 100,001 × 1 test (where each row has a single element) and the tiny-values test exist.
- **`weight` indexed by row** instead of by column: *Wrong Answer*.
- **Missing barriers** around the shared reduction (`warp_sums` read before all warps have written it, or the factor read before thread 0 has written it): *Wrong Answer*, data dependent (it showed up on the first example and on the 33 × 65 test).
- **`float4` loads for any even `N`**: rows start at `r·N·4` bytes, which is only 16-byte aligned if `N % 4 == 0`. *Runtime Error* (misaligned address) on the N = 1002 test.
- **All-zero rows** (`x = -residual`): with `eps` inside the root the factor is `1/sqrt(eps)` and `out` is exactly 0; a version without `eps` would divide by zero and give NaN. The zero-sum test checks this.

## Going further
Production kernels (vLLM, TensorRT-LLM, FlashInfer) fuse even more: the RMSNorm output is quantized to FP8/int8 in the same kernel ([Per-Row INT8 Quantization](#/arena/quantize-int8)), the preceding residual add can come from an all-reduce epilogue, and each row is kept in registers (`N ≤ 8192` typical) so that the data is read from DRAM once. Related: [RMS Norm](#/arena/rms-norm), [Layer Norm](#/arena/layer-norm), [SwiGLU](#/arena/swiglu).
