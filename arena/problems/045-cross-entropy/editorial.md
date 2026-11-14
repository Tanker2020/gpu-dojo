## Overview
Cross-entropy is [log-softmax](#/arena/log-softmax-rows) plus a *gather* plus a *mean*: for every row `loss = logsumexp(x) - x[label]`, and the output is the average over rows. Everything expensive is the row reduction `logsumexp`, which needs a max (for stability) and a sum of exponentials; the label lookup is a single scattered read per row and the mean is a final reduction over rows. You never need to materialise the probabilities. If you did [Puzzle 22](#/puzzles/p22_softmax) the stable-softmax part is familiar; here it comes with a shape problem.

**Stability:** `exp(1000)` is `inf` in float, so `log(sum(exp(x)))` is `inf` for the logits of the second example. With `m = max(x)`, `log(sum(exp(x - m))) + m` is exactly the same number and never overflows. **Shape:** `N` and `C` range from `1,048,576 x 64` (a million tiny rows) to `2,048 x 32,768` (a few vocabulary-sized rows). One mapping of threads to rows cannot be good at both, and that is the main design decision.

## Approach 1: one thread per row
### Intuition
The first thing that comes to mind: row `i` is independent, so give it a thread. Three loops over the row (max, sum of exponentials, label), one `atomicAdd(out, loss / N)` per row.

### Implementation
```include cuda/naive.cu
```

### Complexity
- A warp's 32 lanes read addresses `C` floats apart, so every load instruction touches 32 different cache lines (uncoalesced); the row is read three times, and only the caches save the second and third pass. With `C = 32,768` and 2,048 rows there are only 2,048 threads (64 warps) on a GPU that wants tens of thousands, and each walks 3 x 32,768 elements serially. With `C = 64` it holds up much better (the rows stay in L1) but it still pays three passes. One float atomic per row.

## Approach 2: a block per row, everywhere
### Intuition
Give every row a whole block of 256 threads. Pass 1 computes the row max (each thread a stride loop, then a shared-memory tree), pass 2 the sum of `exp(x - max)`, and a single thread adds `loss / N` into `out` with an atomic.

### Implementation
```include cuda/alt_block_per_row.cu
```

### Complexity
- Perfect for long rows: coalesced reads, 256 threads cooperating. For `C = 64`, 192 of the 256 threads of every block have nothing to do and two block-wide trees (8 barriers each) are executed for 64 numbers, so it is slow on many short rows. Three shared-memory trees and three `__syncthreads()` pairs per row.

## Approach 3: shape-adaptive kernels and a deterministic finish
### Intuition
**Long rows (C >= 2048): a block per row, one pass.** Each thread keeps an *online* state `(m, s)` (`s = sum of exp(x - m)` relative to the running max `m`) and updates it per element: `if x > m: s = s * exp(m - x) + 1; m = x; else s += exp(x - m)`. States merge associatively (`s = s1 * exp(m1 - m) + s2 * exp(m2 - m)`), so they combine across lanes with shuffles and across warps through shared memory. One read of the row (`float4` loads when `C % 4 == 0`). Then thread 0 forms `loss = m + log(s) - x[label]`.

**Short rows (C < 2048): a warp per row, grid-stride over rows** with a fixed grid of 396 blocks. For a row of 64 numbers, the online merge (2 shuffles and a rescale per round, five rounds) costs more than the loads. A plain two-pass version is cheaper: each lane takes the max of its strided elements, a 5-step `fmaxf` shuffle reduction, then the sum of `exp(x - max)` and a 5-step add reduction; the second read of the row comes from the L1.

**Finish:** each block sums the losses of its rows into one partial, writes it to a scratch array, `__threadfence()`s and takes a ticket; the last block adds up the partials and writes `total / N`. No float atomics, deterministic, and no `cudaMemset` of `out` (the last block resets the ticket for the next call).

### Implementation
```include cuda/solution.cu
```

### Complexity
- One read of the logits (`4 * N * C` bytes), one launch, a few KB of scratch. Both shapes run at the DRAM limit.

## Performance on your GPU
```perf-table
```
Test 1 (2,048 rows x 32,768 classes, 268 MB of logits) takes 0.422 ms, 636 GB/s; test 2 (1,048,576 rows x 64) takes 0.463 ms, 589 GB/s. Block-per-row (Approach 2) is nearly as fast on the long rows (0.507 ms) and 12.5 times slower on the short ones (5.802 ms). Thread-per-row is 9.8 times slower on the long rows (4.123 ms) and 3.2 times slower on the short ones (1.466 ms). A first version of the short-row kernel used the online merge and reached only 450 GB/s; replacing it with two cheap passes bought 20%.

## Common mistakes
- **No max subtraction**: `exp(1000)` overflows to `inf`, the loss becomes `inf` or `NaN` (*Wrong Answer* on the huge-logit example).
- **Forgetting to rescale when the running max changes**, or merging two online states without rescaling (`s = s1 + s2`): correct whenever the maxima coincide, wrong on the large-magnitude test (*Wrong Answer*).
- **Reading the wrong element for the label** (`x[0]`, `x[label + 1]`, or indexing with the row-major stride `N` instead of `C`): *Wrong Answer*, or *Memory Error* when the index leaves the matrix.
- **`float4` loads on rows that are not 16-byte aligned** (`C % 4 != 0`): a misaligned-address crash (*Runtime Error*) or garbage. Check `C % 4` before vectorising, or fall back to scalar loads.
- **Dividing by `N * C`** or by the number of blocks instead of `N` (*Wrong Answer*).
- **A grid-stride loop that never strides** with fewer threads than rows, or a ticket counter that is not re-armed for the next call (*Wrong Answer*: rows are skipped or `out` is never written).

## Going further
Real implementations fuse this loss into the output projection of a language model so the `N x C` logits (for `C = 128,000` that is enormous) never fully materialise: they process the vocabulary in chunks, keeping the online `(m, s)` state per token. The backward pass is `softmax(x) - onehot(label)`, which reuses the same `(m, s)`. See [Softmax](#/arena/softmax) and [Log-Softmax (rows)](#/arena/log-softmax-rows) for the building blocks and [KL Divergence](#/arena/kl-divergence) for the relative of this loss that compares two full distributions.
