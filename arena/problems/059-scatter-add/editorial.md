## Overview
Scatter-add (`out[idx[i]] += val[i]`) is the part of many algorithms where different elements want to update the same location: gradients of an embedding table, message passing on graphs, weighted histograms. With duplicate indices a plain `out[j] += v` is a race (read-modify-write from several threads loses updates), so the update must be an **atomic**. Everything else is about **contention**: how many threads hit the same address at the same time.

- Updates to *different* addresses are handled in parallel by the L2 cache (each L2 slice executes atomics itself), and the GPU hides their latency. On this GPU 32 million atomics to a million bins finish in 0.8 ms.
- Updates to the *same* address are serialized in one L2 slice. When 90% of the updates fall in 8 bins it takes 6.9 ms, 8 times longer.
- Atomics inside **shared memory** are much cheaper than global ones, which is what makes the privatization trick of [Histogram](#/arena/histogram) work.

Float addition is not associative, so the result depends on the order of the atomics. The checker therefore allows an error proportional to the total magnitude added into each bin (`2e-6` relative), which any correct accumulation order satisfies and a dropped update does not. If you did [Puzzle 18](#/puzzles/p18_reduce_sum) and [Puzzle 21](#/puzzles/p21_histogram) these are the tools you need.

## Approach 1: one global atomic per update
### Intuition
Thread `i` does `atomicAdd(&out[idx[i]], val[i])`. It is the obvious correct answer.

### Implementation
```include cuda/naive.cu
```

### Complexity
`N` atomics, `8N` bytes of reads. Speed depends on the index distribution, not on `N` alone: 0.823 ms for 32M uniform updates into 1M bins, 1.211 ms into 4096 bins (many threads hit the same few addresses), and 6.908 ms when 90% of them go into 8 bins.

## Approach 2: combine the duplicates inside a warp first
### Intuition
`__match_any_sync(mask, key)` returns for every lane the set of lanes holding the same key. The leader of each group adds up the group's values with shuffles and issues one atomic for the whole group. With 8 hot bins taking 90% of the updates a warp has many lanes with equal keys, so there are several times fewer atomics; with all-distinct keys it just adds a few instructions per element.

### Implementation
```include cuda/alt_warp_aggregated.cu
```

### Complexity
Same traffic, at most `N` atomics and typically far fewer for skewed data. It fixes the hot-bin case (1.981 ms instead of 6.908 ms), is unchanged for uniform data, but does nothing for the `M = 4096` uniform case, where updates to the same address come from *different warps*.

## Approach 3: a private copy per block when `M` is small, warp aggregation otherwise
### Intuition
If the output fits in shared memory (`M <= 12288` floats = 48 KB), every block accumulates into its own copy with cheap shared-memory atomics (each block grid-strides over the updates, so a few hundred blocks are enough) and finally adds its copy to `out` with `M` global atomics. Global contention disappears: the total number of global atomics is `M * blocks` instead of `N`. For a larger `M` the copy cannot live in shared memory, so the solution falls back to approach 2.

### Implementation
```include cuda/solution.cu
```

### Complexity
Small `M`: `N` shared atomics plus `M * blocks` global ones, `8N` bytes of reads: bandwidth-bound. Large `M`: as approach 2. A sort-based method (sort the updates by index, then a segmented reduction, see [Segmented Prefix Sum](#/arena/segmented-prefix-sum)) is deterministic and immune to every distribution, but moves much more data.

## Performance on your GPU
```perf-table
```
32M updates, M = 1,000,000 uniform: every version takes about 0.823 ms (321 GB/s counted; the atomics, not the DRAM, are the limit, and distinct addresses do not interfere). M = 4096 uniform: privatization wins, 0.420 ms against 1.211 ms (2.9 times). M = 1,000,000 with 90% of the updates in 8 bins: warp aggregation brings it from 6.908 ms to 1.981 ms (3.5 times faster); the remaining gap to the uniform case is the contention that survives aggregation (up to 32 same-address updates become 1, but the 8 hot addresses still receive millions of atomics). The score is the geometric mean of the three benchmarks, so the naive version is one tier lower. Note how misleading a benchmark with one distribution would be: on uniform data the naive kernel is as good as anything.

## Common mistakes
- **A plain `out[idx[i]] += val[i]`** (or `priv[...] += ...`) instead of an atomic: lost updates, wrong as soon as an index repeats (the first example). *Wrong Answer*.
- **Starting from zero instead of adding to `out`**: `out` is in/out; a `cudaMemset` or a flush that stores (`out[j] = priv[j]`) discards the initial values and the other blocks' contributions. The second example has non-zero initial data. *Wrong Answer*.
- **A flush with a non-atomic `+=`** when there is more than one block: blocks overwrite each other's sums. *Wrong Answer*.
- **Forgetting to zero the private copy** (shared memory is uninitialized), or missing `__syncthreads()` between zeroing/accumulating/flushing: *Wrong Answer* (the missing barrier before the flush is a race that the tests do show).
- **Shared memory over 48 KB without opting in**: asking for 64 KB of dynamic shared memory fails the launch (*Runtime Error*, invalid argument). To use more you need `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
- **Warp aggregation done wrong**: only the leader's own value added, or `v * count` (all lanes assumed equal): *Wrong Answer*; letting inactive tail lanes (index `-1`) issue an atomic: *Memory Error*, although every output is correct.
- **Latent**: undersizing the dynamic shared memory by one element is not detected, because shared allocations are rounded up; always compute the size from `M`.

## Going further
Deterministic variants (sorting by index and reducing segments, or two-phase partial sums per block) matter for reproducible training. Graph frameworks use scatter-add as their aggregation primitive and combine it with CSR formats ([SpMV](#/arena/spmv-csr)) when the graph is static. Hash-based shared-memory aggregation extends the privatization idea to large `M` with few distinct indices per block. Related: [Histogram](#/arena/histogram), [Embedding Lookup](#/arena/embedding-lookup) (its forward pass), [Gather](#/arena/gather).
