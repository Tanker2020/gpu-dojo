## Overview
A copy has no arithmetic and no data reuse, so its speed is the achievable DRAM bandwidth. The whole problem is *thread-to-data mapping*: with a 2D grid, `threadIdx.x` must run along the row-major fast dimension (the columns). Get that right and the kernel reaches the memory limit; swap the axes and it is several times slower, while still being correct. See [Puzzle 7](#/puzzles/p07_blocks_2d) for 2D launches and [Puzzle 20](#/puzzles/p20_transpose) for why coalescing matters.

## Approach 1: Rows on `x` (strided)
### Intuition
A common first attempt writes `row = blockIdx.x * blockDim.x + threadIdx.x` and `col = blockIdx.y * blockDim.y + threadIdx.y`, because "x comes first". It copies correctly, but the 32 threads of a warp now have consecutive *rows*, so their addresses are `N` floats apart: each load and store touches a different 32-byte sector and most of every fetched sector is wasted.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Useful traffic is `8 * M * N` bytes, but the strided pattern fetches whole sectors for single floats: up to 8x more DRAM traffic than needed, bounded in practice by the caches.

## Approach 2: Columns on `x` (coalesced)
### Intuition
Let `x` be the column. A warp then covers 32 consecutive floats of a row (128 bytes, one cache line) with one load and one store transaction. Guard both dimensions.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `8 * M * N` bytes, every byte useful. Arithmetic intensity 0.

## Approach 3: `cudaMemcpy` device to device
### Intuition
Because the whole matrix is one contiguous block, the runtime's own copy engine does the job in one call. This is the library answer and a good yardstick: a hand-written kernel cannot beat it by much.

### Implementation
```include cuda/alt_memcpy.cu
```

## Performance on your GPU
```perf-table
```
The 4096 x 6144 matrix is 101 MB each way, well beyond the 48 MB L2. Measured here: the coalesced kernel takes 0.322 ms (624 GB/s against a ~672 GB/s peak), `cudaMemcpy` takes 0.323 ms (624 GB/s), and the version with rows on `x` takes 1.184 ms (170 GB/s), 3.7x slower.

## Common mistakes
- **Rows on `x`**: correct but several times slower (above). The judge reports it as an Accepted solution with a poor performance tier.
- **Guarding only one dimension**: threads of the last block row/column write past `output`. *Wrong Answer* (canary) or *Memory Error*.
- **Swapping `M` and `N`** in the index (`row * M + col`): wrong elements or out-of-bounds access on non-square matrices. *Wrong Answer*.
- **Forgetting that sizes are not multiples of the block size**: the `31 x 67` and `1001 x 999` tests leave partial blocks in both directions.

## Going further
Real copies of strided or sub-matrices use `cudaMemcpy2D` or a custom kernel with pitched indexing; the rule from this problem (fastest-varying index on `threadIdx.x`) is the first thing to check in any memory-bound kernel. See Matrix Transpose for what to do when the input and the output cannot both be walked along rows.
