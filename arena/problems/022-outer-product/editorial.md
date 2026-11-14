## Overview
The outer product writes `M * N` floats from only `M + N` inputs, so it is pure write bandwidth. Everything depends on the thread-to-data mapping: the column must be on `threadIdx.x` so that a warp writes a full 128-byte line ([Puzzle 7](#/puzzles/p07_blocks_2d), and [Puzzle 5](#/puzzles/p05_broadcast) for the broadcast of `u` and `v`).

## Approach 1: Rows on x
### Intuition
Mapping `threadIdx.x` to the row `i` is correct, but the 32 lanes of a warp write addresses `N` floats apart, one sector each, using 4 of 32 bytes.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Useful traffic `4 * M * N` bytes, but the stores are scattered over 32 lines per warp instruction.

## Approach 2: Columns on x
### Intuition
`j` on `threadIdx.x`: a warp writes 32 consecutive floats; `u[i]` is a broadcast, `v[j]` a coalesced read that all rows of the block reuse from L1.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `4 * M * N + 4 * (M + N)` bytes; arithmetic intensity 1/4 FLOP per byte. Memory-bound.

## Approach 3: Flat 1D index
### Intuition
One thread per output with `i = k / N`, `j = k % N`. Integer division is cheap next to the memory time, and consecutive threads are consecutive columns, so it is as fast as the 2D version.

### Implementation
```include cuda/alt_flat.cu
```

### Complexity
- The same traffic as the 2D version; a 64-bit division per element is the only extra work.

## Performance on your GPU
```perf-table
```
8192 x 8192 writes a 268 MB matrix. Measured: the 2D coalesced kernel 0.490 ms (548 GB/s), the flat kernel 0.500 ms, the rows-on-x kernel 2.747 ms (98 GB/s), 5.6x slower. The IEEE product of two floats is exactly rounded, so any correct mapping gives bit-identical results.

## Common mistakes
- **Rows on x**: correct but *very slow*.
- **Swapping `M` and `N`** in the index (`i * M + j`): *Wrong Answer* on non-square shapes.
- **Guarding one dimension only**: the last blocks write out of bounds; *Wrong Answer* (canary) or *Memory Error*.
- **`i * N` in `int`** overflows above 2^31 elements: this problem caps at 100M, but cast to `size_t` anyway.
- **Computing `v[j] * u[i]` in `double`** and rounding: result can differ by an ulp; the comparison is exact.

## Going further
The outer product is the rank-1 update at the heart of GEMM (a matrix product is a sum of outer products), and of attention's `q k^T` for a single pair. Fusing it with its consumer, so that the `M x N` matrix is never written, is usually the real optimization.
