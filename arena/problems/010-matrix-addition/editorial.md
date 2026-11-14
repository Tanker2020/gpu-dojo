## Overview
Matrix addition is vector addition with a two-dimensional index space. The matrix is stored contiguously, so it can be processed either with a 2D grid (as taught in [Puzzle 4](#/puzzles/p04_map_2d) and [Puzzle 7](#/puzzles/p07_blocks_2d)) or as one long vector of `M * N` elements. The things to get right are which of `x` and `y` is the column, the guard on both dimensions, and the row-major index.

## Approach 1: 2D grid, one thread per element
### Intuition
Map `threadIdx.x` / `blockIdx.x` to the column and `threadIdx.y` / `blockIdx.y` to the row. Because the matrix is row-major, consecutive columns are consecutive in memory, so the 32 threads of a warp (consecutive `x`) read and write 128 contiguous bytes: coalesced. Use `(size_t)row * N + col` for the index so huge matrices cannot overflow 32-bit integers.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `M * N` additions; traffic `12 * M * N` bytes. Arithmetic intensity `1/12` FLOP per byte: memory-bound.
- Coalesced as long as `x` is the column.

## Approach 2: Treat the matrix as one long vector
### Intuition
An elementwise operation does not care about the shape: `A`, `B`, `C` are three contiguous arrays of `M * N` floats, so the 1D kernel from Vector Addition works unchanged with `n = M * N`. This is simpler, avoids the two-dimensional guard and is equally fast; the 2D grid only pays off when the position `(row, col)` matters (as in the transpose or stencils).

### Implementation
```include cuda/alt_flat.cu
```

## Performance on your GPU
```perf-table
```
The 4096 x 6144 benchmark moves 302 MB, far above the 48 MB L2. Measured here: the 2D kernel takes 0.476 ms (634 GB/s against a ~672 GB/s peak) and the flat kernel 0.477 ms (633 GB/s). Both are at the memory limit, so the problem is not performance-graded.

## Common mistakes
- **Guarding only one dimension**: with `col < N` but no `row < M` check the last block row writes past `C`. *Wrong Answer* (canary) or *Memory Error*.
- **Swapping `M` and `N`** in the guard or in the index (`row * M + col`): on non-square matrices this reads and writes wrong elements or goes out of bounds. *Wrong Answer*; the `33 x 65` and `65 x 33` tests catch it.
- **`x` as the row**: still correct, but each warp accesses addresses `N` floats apart, so the kernel becomes several times slower (see Matrix Copy for the measurement).
- **32-bit overflow** in `row * N + col` for matrices over 2^31 elements: not reachable under the constraints here, but use `size_t` out of habit.

## Going further
Every elementwise tensor operation (bias add, residual add, scaling) is this kernel in disguise. Frameworks flatten contiguous tensors to 1D for exactly the reason above and only keep the multi-dimensional index when broadcasting or striding requires it. See Matrix Copy, Matrix Transpose and Vector Addition.
