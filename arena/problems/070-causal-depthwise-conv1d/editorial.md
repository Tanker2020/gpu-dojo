## Overview
Mamba, Hyena and many other sequence models start each block with a short **causal depthwise convolution**: every channel is filtered by its own `K`-tap filter (usually `K = 4`) that only looks at the current and the previous `K - 1` samples. "Depthwise" means that channels never mix (so it is `batch · C` independent 1-D convolutions), "causal" means that the output at time `t` cannot depend on the future; samples before the start count as zero.

Arithmetic per output is `2K` flops against 8 bytes of traffic, so even for `K = 16` this is a **memory-bound stencil**. The only inefficiency to avoid is reading the same input sample `K` times from DRAM, or reading it with a bad access pattern. Convolution background: [Puzzle 11](#/puzzles/p11_conv1d).

## Approach 1: one thread per (batch, channel) row
### Intuition
The channels are independent, so give each row to a thread, which walks along `t` and computes each output from `K` samples. Simple, no synchronization.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(batch·C·L·K)` work. The 32 threads of a warp read 32 rows `L` floats apart (no coalescing), every sample is loaded `K` times from the cache of its own thread, and there are only `batch·C` threads (8,192 for the first benchmark, 4,096 for the second). It is 3.7 times slower than the best kernel with `K = 4`, and 24 times slower with `K = 16` and long rows.

## Approach 2: one thread per output
### Intuition
Consecutive threads handle consecutive outputs; each thread reads its `K` samples and weights from global memory. The K reads of neighbouring threads overlap, so the L1 cache serves almost all of them.

### Implementation
```include cuda/alt_thread_per_output.cu
```

### Complexity
`O(batch·C·L·K)` work and loads. With `K = 4` the L1 cache makes this exactly as fast as the tiled kernel (0.432 ms, memory-bound); with `K = 16` the 16 loads per output start to cost: 1.12 ms against 0.90 ms (1.24 times). This is the mapping that most people write first, and it is a good one.

## Approach 3: tile in shared memory, several outputs per thread (the solution)
### Intuition
A block handles 1024 consecutive outputs of one (batch, channel) row. It first stages the 1024 + `K - 1` samples it needs in shared memory (zero where the index is before the start of the row), together with the channel's `K` weights; the `K - 1` extra "halo" samples are what makes the first outputs of the tile correct. Each thread then computes four outputs (`t`, `t + 256`, `t + 512`, `t + 768` inside the tile), so shared-memory reads are conflict-free and the global stores are coalesced. The input is read once from DRAM, the weights are broadcast.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(batch·C·L·K)` flops, 8 bytes of DRAM traffic per output. The grid is `(tiles, C, batch)`, so a block never crosses a row boundary and the halo never reads the neighbouring row.

## Performance on your GPU
```perf-table
```
`(8, 1024, 4096, K = 4)`: the tiled kernel takes 0.432 ms (621 GB/s, 92% of the DRAM peak); the per-output kernel 0.432 ms; the per-row kernel 1.585 ms (3.7 times). `(2, 2048, 16384, K = 16)`: 0.904 ms (594 GB/s), 1.119 ms and 21.9 ms (24 times). The per-output mapping only loses once `K` is large; the per-row mapping loses always.

## Common mistakes
- **Reversed taps**: the last tap multiplies the current sample (`w[c][K-1] · x[t]`). Flipping the order computes a true (flipped) convolution of the other direction. *Wrong Answer* on the first example.
- **No halo**: the first `K - 1` outputs of every tile see wrong samples (or nothing). *Wrong Answer*.
- **No zero padding at the start of a row**: reading `x[t - (K-1) + j]` for negative indices touches the previous row (or the memory before the array), so the first `K - 1` outputs of each row are wrong, and for the first row it is out-of-bounds. I observed *Wrong Answer* (example 2, a row following another one).
- **No upper bound on the staged samples**: the last tile of the last row reads past the end of `x`. All outputs are right, so the verdict is *Memory Error*.
- **Missing bias**, or the bias of the wrong channel (`w` or `bias` indexed with the batch index instead of the channel): *Wrong Answer*.
- **Shared array one halo too small** (declared for `K ≤ 8` but used with `K = 16`): neighbouring variables overwritten. *Wrong Answer* on the `K = 16` test.
- **Missing `__syncthreads()`** after staging the tile: *Wrong Answer*, from the first test with several warps.
- **No guard on the output** for a partial tile: writes past the row (past the array for the last row): *Wrong Answer*, caught by the canary.

## Going further
Real implementations (the `causal-conv1d` kernel of Mamba) fuse the SiLU activation, support channel-last layouts, and keep a rolling state of the last `K - 1` samples so that decoding one token at a time costs no memory traffic for the previous samples. For larger filters, or filters shared across channels, the approach changes to FFT-based convolution or to tensor cores. Related: [2D Convolution](#/arena/conv2d), [Gaussian Blur](#/arena/gaussian-blur), [Linear Recurrence](#/arena/linear-recurrence) (the other half of a Mamba block).
