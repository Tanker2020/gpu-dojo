## Overview
One-hot encoding reads `N` labels (4 bytes each) and writes an `N x C` matrix that is almost entirely zeros: for `C = 128` the writes are 128 times larger than the reads, so everything depends on how efficiently you write. As in [Puzzle 7](#/puzzles/p07_blocks_2d), the fastest-varying index (the column) must be on `threadIdx.x`.

## Approach 1: One thread per row
### Intuition
Each thread takes a label and writes its whole row in a loop. The lanes of a warp write addresses `C * 4` bytes apart, so each store instruction touches 32 different 32-byte sectors and writes only 4 bytes into each.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Useful traffic is `4 * N * C` bytes, but the scattered write pattern wastes most of each sector until the L2 merges partial writes; the SM issues many more store transactions than needed.

## Approach 2: One thread per element, columns on x
### Intuition
A 2D grid with `j` (column) on `threadIdx.x`: a warp writes 32 consecutive floats, one 128-byte line. The label `labels[i]` is the same for all lanes of a warp row, so it is a broadcast load served by L1.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic: `4 * N + 4 * N * C` bytes, all of it useful and coalesced. Arithmetic: one compare per element.

## Performance on your GPU
```perf-table
```
N = 500,000, C = 128 writes a 256 MB matrix (beyond the L2). Measured: 0.480 ms (537 GB/s) for the element-per-thread kernel against 2.743 ms (94 GB/s) for the row-per-thread kernel, 5.7x slower. This gap is why `perf` stays on.

## Common mistakes
- **Writing only the 1** and assuming the buffer is zeroed: the output starts with garbage. *Wrong Answer* (the harness pre-fills `out`).
- **`out[j * N + i]`** (column-major) or swapped `N`/`C`: *Wrong Answer*.
- **Missing guard on one dimension**: writes past the end of `out`; *Wrong Answer* (canary) or *Memory Error*.
- **Row per thread**: correct but *very slow* here.
- **`int` overflow** on `i * C + j` for huge matrices: cast to `size_t`.

## Going further
In practice one-hot targets are rarely materialized: losses take the integer label directly (cross-entropy) and embedding lookups replace `one_hot @ W` with a gather. Materializing is needed for tools that expect dense input. See Gather and Embedding Lookup.
