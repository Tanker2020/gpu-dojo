## Overview
`softmax(Q Kᵀ / √d) V` looks like two matrix multiplications with a softmax in between, and the straightforward implementation writes the `M × N` score matrix to memory and reads it back twice. For long sequences that matrix is huge (268 MB for 8192 × 8192 floats) and moving it dominates the runtime. The key insight, the one behind FlashAttention, is that **softmax can be computed online**: keep a running maximum and a running sum per query row and rescale the partial result whenever the maximum grows. Then the scores never need to leave the chip. It builds on the tiled multiplication of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the stable softmax of [Puzzle 22](#/puzzles/p22_softmax).

## Approach 1: Three kernels, materialized scores
### Intuition
`S = Q Kᵀ / √d` as an `M × N` matrix (one thread per score), then a row-wise stable softmax in place (subtract the row maximum, exponentiate, normalize), then `O = S V` (one thread per output element).

### Implementation
```include cuda/naive.cu
```

### Complexity
- FLOPs: `4 * M * N * d` (two matrix products), plus `O(M * N)` exponentials.
- Global traffic: the `M * N` scores are written, read by softmax, written again, and read by the final product: about `4 * M * N * 4` bytes on top of the inputs, plus a scratch buffer of `4 * M * N` bytes. Each of the three kernels is also written with the simplest possible mapping: uncoalesced `K` reads and a single thread per row for the softmax.

## Approach 2: Fused attention with online softmax
### Intuition
A block owns 32 query rows. It streams `K` and `V` in tiles of 16 keys through shared memory. For each tile it computes the scores of its 32 rows, and each row keeps three running values: the maximum `m` seen so far, the sum `l = Σ exp(s − m)`, and the output accumulator `acc = Σ exp(s − m) · v`. When a tile raises the maximum from `m_old` to `m_new`, everything accumulated so far was scaled by `exp(−m_old)` and must be multiplied by `exp(m_old − m_new)`; the new tile's probabilities use the new maximum. At the end `O = acc / l`.

Implementation details:
- A thread block of 256 threads is arranged as 32 rows × 8 threads. Thread `(r, c)` computes two scores per tile and later owns output columns `c, c+8, c+16, ...` of row `r`, so the output accumulators live in registers.
- The 8 threads of a row are adjacent lanes of one warp, so the row maximum and row sum are 3-step shuffles (`__shfl_xor_sync`), and the exchange of probabilities through shared memory only needs `__syncwarp()`.
- Shared-memory rows of `Q` and `K` are padded (`d + 1`) to avoid bank conflicts; `exp2f` with the scale pre-multiplied by `log2(e)` replaces `expf`.
- Keys beyond `N` in the last tile are masked with `−∞` so they get probability exactly 0.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same `4 * M * N * d` FLOPs, but global traffic is only the inputs and the output plus `K`/`V` re-reads (one pass over `K` and `V` per block of 32 queries); no scratch memory, no `M × N` matrix.
- Shared memory per block: about `(32 + 16) * (d + 1) + 16 * d + 32 * 17` floats, 17 KB for `d = 64`.

## Performance on your GPU
```perf-table
```
The benchmark uses `M = N = 8192, d = 64`, i.e. 17.2 GFLOP. The fused kernel takes about 6.4 ms (2.7 TFLOP/s); the three-kernel version takes about 26 ms (0.66 TFLOP/s), 4.1 times slower, and needs a 268 MB scratch matrix. Neither is close to this GPU's FP32 peak (~44 TFLOP/s): the fused kernel does only 2 FLOPs per shared-memory load, so it is limited by shared-memory bandwidth, not by DRAM. Production kernels use register tiling and tensor cores (WMMA/MMA) to go an order of magnitude beyond this.

## Common mistakes
- **No max-subtraction**: scores around ±100 overflow `exp` to infinity and produce NaN (*Wrong Answer*; the "large scores" test targets it).
- **Not rescaling the accumulator when the maximum grows** (`corr`): only visible when the maximum changes between tiles, so single-tile tests pass and the multi-tile ones fail (*Wrong Answer*).
- **Not masking the tail tile**: keys beyond `N` read as zero rows, but a zero score still gets probability `exp(0 − m)`, which pollutes the sum (*Wrong Answer*, e.g. `N = 3` or `N = 45`).
- **Applying the `1/√d` scale to the wrong thing** (or not at all): *Wrong Answer*.
- **Missing synchronization around the shared tiles** (reloading `K`/`V` while other threads still read them): racecheck reports a hazard (*Race Detected*), and the output can be corrupted.
- **Dividing by `l` per tile instead of once at the end**: *Wrong Answer* as soon as there are two tiles.

## Going further
FlashAttention (Dao et al.) is this algorithm with tensor-core tiles and careful pipelining; FlashAttention-2 and -3 improve work partitioning across warps and use asynchronous copies. Variants that only change the mask (causal, sliding window) or the head layout (multi-query, grouped-query) reuse the same online-softmax loop; decoding with a paged KV cache is the same loop with an indirection. See the related causal-attention and flash-attention problems.
