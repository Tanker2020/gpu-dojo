## Overview
KL divergence compares two distributions row by row: `KL(P || Q) = sum_j P[j] * ln(P[j] / Q[j])`. Computationally it is a **row reduction over two inputs**, the same shape as [RMS Norm](#/arena/rms-norm) or a batched dot product, and as with [Cross-Entropy](#/arena/cross-entropy) the mapping of threads to rows depends on the shape. Unlike cross-entropy there is no max to track and no cross-row combination: each row's answer is one float, written directly.

What the problem is really about is the **zeros**. A probability distribution with exact zeros (padding tokens, a masked vocabulary, one-hot targets) is normal, and `0 * log(0 / q)` is `0 * -inf = NaN` in floating point. By convention such terms are 0. If `Q` is also 0 there it is `0 * log(0/0)`, also NaN. The guard `p > 0 ? p * log(p / q) : 0` is mandatory, and the tests contain rows with 97% zeros, one-hot rows and `Q == P` rows to prove it. Also remember KL is asymmetric: `KL(Q || P)` is a different number.

## Approach 1: one thread per row
### Intuition
Row `i` is independent, so give it a thread that loops over `C`.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `8 * N * C` bytes, but lane `l` of a warp reads address `row_l * C + j` for the same `j`: 32 different cache lines per load (uncoalesced). With 2,048 long rows there are only 2,048 threads, each serially walking 16,384 elements. With 524,288 short rows (C = 64) the rows stay resident in L1 and it does much better.

## Approach 2: a block per row (always)
### Intuition
A block of 256 threads per row, scalar loads with a stride loop, a shared-memory tree to combine. Coalesced and parallel inside the row.

### Implementation
```include cuda/alt_block_per_row.cu
```

### Complexity
- Same `8 * N * C` bytes, perfectly coalesced. On rows of length 16,384 it is as fast as it can be. On rows of 64 entries 192 of the 256 threads idle, the tree needs 8 barriers for 64 numbers, and each block does very little before it is replaced.

## Approach 3: block per row for long rows, warp per row for short rows
### Intuition
The cost model has two regimes. **Long rows (C >= 1024)**: one block per row, `float4` loads of both `P` and `Q` when the row start is 16-byte aligned (`C % 4 == 0`; otherwise scalar loads), private sums, a warp shuffle reduction and one shared-memory step. **Short rows**: one warp per row, 8 rows per block, consecutive lanes read consecutive elements (still fully coalesced for `C >= 32`), and the row is reduced with five shuffles and no shared memory and no barrier at all. The warp that owns an out-of-range row simply returns (the whole warp leaves together, so no barrier is endangered).

The term itself is `p > 0 ? p * __logf(p / q) : 0`. `__logf` is the fast hardware log (a couple of ulp) and the tolerance allows it; `logf` costs more instructions but memory-bound kernels do not care.

### Implementation
```include cuda/solution.cu
```

### Complexity
- `8 * N * C` bytes, one launch, no scratch. Both regimes run near the DRAM limit.

## Performance on your GPU
```perf-table
```
Long rows (2,048 x 16,384, 268 MB read): the solution takes 0.419 ms, 641 GB/s; the plain block-per-row kernel is within a few percent (0.440 ms), and thread-per-row is 10.7 times slower (4.481 ms). Short rows (524,288 x 64): the solution takes 0.429 ms, but block-per-row needs 1.617 ms (3.8 times slower: 75% idle threads) and thread-per-row 1.235 ms (2.9 times slower, helped by L1 residency). The geometric mean of the two tests decides the tier, and only the shape-adaptive version is gold on both.

## Common mistakes
- **No guard for `P == 0`**: `0 * log(0)` is NaN and one NaN spoils the whole row (*Wrong Answer* on the sparse and one-hot tests).
- **Swapping the arguments**: `P * log(Q / P)` or `KL(Q || P)` instead of `KL(P || Q)` (*Wrong Answer*; sign flipped or a different number).
- **`float4` loads for every `C`**: the rows of an odd-width matrix are not 16-byte aligned, so the loads are misaligned and fault (*Runtime Error*) or read garbage (*Wrong Answer*). The `C = 4099` test is there for this.
- **Dropping the last element(s)** of a row when the vector loop leaves a remainder (*Wrong Answer*).
- **Not guarding the row index** in the warp-per-row kernel: the last block has warps with no row, and they read and write out of bounds (*Memory Error*, or *Wrong Answer* from the output canary).
- **Natural log vs log2** (`log2f` / `__log2f`): off by a factor 0.69 (*Wrong Answer*).

## Going further
This divergence is the distillation loss between a teacher and a student, the regulariser of VAEs, and the policy-versus-reference penalty in RLHF, where `P` and `Q` come from a softmax over a 100,000-entry vocabulary and are never stored: the kernel is fused with the softmax (see [Cross-Entropy](#/arena/cross-entropy) and [Softmax](#/arena/softmax)) and computes the log-ratio from log-probabilities, `sum p * (log p - log q)`, to avoid the division. Related: Jensen-Shannon divergence (two KLs against the midpoint distribution) and the Wasserstein-style metrics which need sorting.
