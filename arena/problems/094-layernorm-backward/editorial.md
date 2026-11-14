## Overview
[LayerNorm forward](#/arena/layer-norm) is one row reduction pair (mean, variance) and an elementwise pass. The backward pass has two parts with opposite shapes:

- **`dx` is row-wise.** For row `i` with `xhat = (x - mean) * rstd` and `g = dy * gamma`, `dx = rstd * (g - mean(g) - xhat * mean(g * xhat))`. Two reductions along the row (on top of the two of the forward statistics), then an elementwise pass. The `- mean(g)` term is the effect of the mean on every other element, and `- xhat * mean(g * xhat)` the effect of the variance; leaving out either one gives a plausible-looking but wrong gradient.
- **`dgamma` and `dbeta` are column sums over all rows.** `dgamma[j] = Σᵢ dy * xhat` and `dbeta[j] = Σᵢ dy`: `D` outputs, each summing `N` terms. `D` is 64 to 4096 and `N` is up to millions, so there are very few outputs for a lot of input.

A good kernel reads `x` and `dy` once and writes `dx` once: **12 bytes per element**, so the target is memory bandwidth (672 GB/s on this card), and the design question is how to produce the column sums without a second pass or a serialized atomic. The formulas were checked against central finite differences of the forward pass in double precision during development (largest relative discrepancy 1e-8 on six small shapes, including variance close to eps, and mean 100 with standard deviation 2).

Numerics also matter. The variance must be computed as the mean of squared deviations from the mean (a second pass over data that is still in registers), not as `E[x²] - mean²`: with a mean of 1000 and a standard deviation of 1 the second form subtracts two numbers around `10⁶` in float, with a spacing of 0.06, and has no correct digits left in a variance of 1. A row of identical values has variance 0; `eps` keeps `rstd` at `1/sqrt(eps)` and `xhat` is 0.

## Approach 1: block per row for `dx`, thread per column for the sums
### Intuition
Kernel 1: one block per row, block reductions for mean, `rstd`, and the two row means; it writes `dx` and saves each row's `mean` and `rstd`. Kernel 2: one thread per **column** loops over all rows `i`, accumulating `dy * (x - mean[i]) * rstd[i]` and `dy`. Consecutive threads read consecutive columns, so the loads are coalesced.

### Implementation
```include cuda/naive.cu
```

### Complexity
Kernel 2 re-reads `x` and `dy` (20 bytes per element in total) and, worse, has only `D` threads: 64, 256 or 1024 threads on a GPU that wants 100,000, each running a serial chain of dependent loads over `N` rows. 6.7 ms for `N = 65,536, D = 1,024` (more than 5x the 1.2 ms that 12 bytes per element would take at the DRAM peak), 16.3 ms for `D = 256` and 37.5 ms for `D = 64`, i.e. 10 GB/s: the fewer the columns, the worse it gets.

## Approach 2: one block per row, `atomicAdd` into dgamma and dbeta
### Intuition
Do everything for a row in the same block, in one pass: row statistics, `dx`, and then every thread adds `dy * xhat` and `dy` for its columns to the global `dgamma`/`dbeta` with `atomicAdd` (cleared first with `cudaMemset`). One pass over `x` and `dy`.

### Implementation
```include cuda/alt_atomics.cu
```

### Complexity
`2·N·D` atomics onto only `2·D` addresses; atomics to one address are serialized in the L2. For `D = 1,024` the atomics are spread over many addresses and sit behind the memory traffic: 1.48 ms, as fast as the best kernel here. For `D = 256`: 1.92 ms (1.8x); for `D = 64`: 2.32 ms (3.4x): fewer addresses, more rows hitting each. The order of float additions is also nondeterministic, so the result changes in the last digits from run to run (within the tolerance).

## Approach 3: warps of persistent blocks keep the column sums in registers
### Intuition
Let each thread own the same columns for every row it processes. A **group** of `G` threads (32, 64, 128 or 256, chosen from `D` so that each thread has about 4 columns; 256 / G rows per block at once) takes one row: thread `t` holds columns `t, t + G, t + 2G, ...` of `x` and `dy` in registers, so loads are coalesced. The row is reduced in four steps with shuffles (and a shared-memory step across the warps of a group when `G > 32`): mean, then the sum of squared deviations (two-pass), then the two sums for the backward formula, then `dx` is written. In the same step the thread adds `dy * xhat` and `dy` to **register accumulators** for its columns. The blocks are persistent (about 8 per SM, each looping over many rows), so a thread accumulates over thousands of rows without any atomic or any global traffic for them. At the end each block adds its groups' accumulators in shared memory and writes one partial row of length `D`; a second tiny kernel adds the partial rows of all blocks (deterministic, no atomics).

### Implementation
```include cuda/solution.cu
```

### Complexity
12 bytes per element, one pass, no atomics: 1.52 ms for `N = 65,536, D = 1,024` (531 GB/s, 79% of the DRAM peak), 1.07 ms for `D = 256` (577 GB/s) and 0.69 ms for `D = 64` (560 GB/s). The remaining gap to the peak is the latency of four dependent reductions per row and the tail of the persistent loop. The partial-row array costs `2 * 528 * D` floats of scratch and the second kernel is a few microseconds.

## Performance on your GPU
```perf-table
```
The benchmarks use three shapes on purpose: with wide rows (`D = 1,024`) the atomic approach is as good as the best; with narrow rows (`D = 64`) it is 3.4 times slower, and the thread-per-column kernel is 4 to 55 times slower because it has no parallelism. Each array is 130 to 270 MB, well above the 48 MB L2 cache, so the numbers are DRAM numbers.

## Common mistakes
- **Variance as `E[x²] - mean²`**: fine on random data with mean 0, wrong when the mean is large: Wrong Answer on the mean-1000 test (11 of 22 pass) with `dx` off by several percent.
- **Forgetting `eps`** (or adding it outside the square root): rows with variance 0 give `rstd = inf` and `dx` NaN, and even Example 2 (variance 2.5e-5 against `eps = 1e-4`) is off by a factor: Wrong Answer on Example 2 (1 of 22 pass).
- **Dropping a term of `dx`**: without `- xhat * mean(g * xhat)`, or without `- mean(g)`, or without the `gamma` factor in `g`: Wrong Answer on Example 1, every time.
- **Unbiased variance** (dividing by `D - 1`): Wrong Answer on Example 1. **Not masking the padding** (threads or columns past `D` that read 0 and are counted as data in the variance): Wrong Answer on Example 1 (`D = 3` with 32 lanes).
- **dgamma and dbeta**: `dgamma` without `xhat` (just `Σ dy`), or `dbeta` multiplied by `xhat`: each fails on Example 1 while `dx` is right, which is why the three outputs are judged separately. Dropping the last partial row (or the last row, `i < N - 1`) of the column sums: Wrong Answer on Example 1 (with `N = 2` the second row is already half of the sum).
- **Atomics**: forgetting to clear `dgamma`/`dbeta` first (the output is uninitialized memory, Wrong Answer), or replacing `atomicAdd` by `+=` (a lost-update race, Wrong Answer on Example 1 with only two rows).
- **Missing barrier between a block reduction's write and read of the partial sums** (here in the group sums): Wrong Answer on the first test with more than one warp per row (a single 4,096-element row; 4 of 22 pass). Racecheck would also flag it; as with any race the verdict is timing-dependent.
- **Reading or writing rows past `N` in the last iteration of a persistent loop**: a stray write past the last row gave Wrong Answer on Example 1 here.

## Going further
- **Use saved statistics.** Training frameworks save `mean` and `rstd` in the forward pass and pass them to the backward kernel, which skips the two statistics passes (here they were recomputed so that the near-zero-variance and large-mean cases test your numerics).
- **RMSNorm** drops the mean terms ([RMSNorm](#/arena/rms-norm)); **BatchNorm** ([BatchNorm](#/arena/batch-norm)) reduces over the other axis, so the roles of the two reductions swap. A **fused residual** (add the residual stream's gradient into `dx`) is a free extra read in this kernel ([Fused Residual RMSNorm](#/arena/fused-residual-rmsnorm)).
- For very large `D` (tens of thousands) a row no longer fits in registers or in one block's L1; the row reductions then use several blocks per row and a cross-block combine, the same two-level scheme that the column partials use here.
- Apex, Triton's tutorials and Liger-Kernel all have this fusion: column partials per program, reduced by a second kernel.
