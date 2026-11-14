## Overview
A transpose does no arithmetic, so only memory behaviour matters. In row-major storage the input is read along rows, but the output must be written along columns of the input. With one thread per element, one of the two accesses is *strided*. The fix is to route data through a shared-memory tile so that both the global read and the global write are coalesced; see [Puzzle 20](#/puzzles/p20_transpose) for the lesson behind this problem.

## Approach 1: Direct transpose
### Intuition
Thread `(r, c)` copies `input[r][c]` to `output[c][r]`. Consecutive threads of a warp have consecutive `c`, so the loads are coalesced, but their stores go to addresses `rows` floats apart: a warp's store touches 32 different 32-byte sectors.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work: `rows * cols` copies; traffic: `8 * rows * cols` bytes (one load + one store per element), no arithmetic.
- The reads use full sectors, but each 4-byte write drags a whole 32-byte sector, so DRAM write traffic is up to 8x larger than necessary.

## Approach 2: Tiled through shared memory
### Intuition
A block handles a 32x32 tile: it reads the tile with coalesced loads into shared memory, synchronizes, then writes the transposed tile with coalesced stores (swapping the roles of `threadIdx.x` and `threadIdx.y` when reading shared memory). The block is only 32x8 threads, so each thread moves four elements. The tile is declared `[32][33]`: with a row stride of 33 floats, the 32 threads reading one tile column fall into 32 different banks.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same work and the same ideal traffic (`8 * rows * cols` bytes), but both global accesses are coalesced, so the achieved bandwidth approaches that of a plain copy.
- Shared memory: `32 * 33 * 4 = 4224` bytes per block.

## Performance on your GPU
```perf-table
```
The 8192 x 6144 float matrix is 201 MB each way, far beyond the 48 MB L2, so these timings measure DRAM. Compare the tiled kernel's GB/s with the ~672 GB/s peak: a transpose that reaches copy speed is as good as it gets. Measured here: the tiled kernel takes about 0.74 ms (542 GB/s) and the direct kernel about 2.09 ms (193 GB/s), so the tiling makes it roughly 2.8x faster and lifts the bandwidth from 29% to 81% of peak.

## Common mistakes
- **Not guarding both dimensions**: non-multiples of 32 make threads write past the end of `output` (*Wrong Answer* via the harness's canary check; *Memory Error* when only a read is out of bounds).
- **Swapping `rows` and `cols`** in the output index (`output[r * cols + c]`): a plain copy rather than a transpose; *Wrong Answer*, caught by the non-square tests.
- **Forgetting `__syncthreads()`** between filling and reading the tile: a race. It can pass the tests by luck, but racecheck reports a hazard: *Race Detected*.
- **Putting `__syncthreads()` inside the bounds `if`**: threads that skip it leave the others waiting; behaviour is undefined (it may hang: *Time Limit Exceeded*).
- **Index arithmetic in `int`**: `r * cols + c` is fine up to 2^31 elements, but cast to `size_t` when matrices can be huge.

## Going further
Transpose is the building block of layout changes (NCHW to NHWC), of the "corner turn" in FFTs and of GEMM variants for transposed operands. In real libraries the transposition is usually *fused* into a neighbouring kernel (the matrix multiply loads its operand through shared memory anyway) rather than run as its own kernel. See also matrix copy and the NCHW-to-NHWC problem.
