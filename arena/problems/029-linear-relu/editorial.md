## Overview
A linear layer is a matrix product `X * W^T` with a bias, and ReLU is applied while the result is still in a register: fusing the epilogue saves a whole read and write of `Y`. The performance question is the usual one for matrix multiplication: reuse. Each element of `X` is needed by `out_f` outputs and each element of `W` by `batch` outputs; shared-memory tiles turn that reuse into on-chip traffic ([Puzzle 15](#/puzzles/p15_matmul_naive), [Puzzle 16](#/puzzles/p16_matmul_tiled)).

## Approach 1: One thread per output
### Intuition
Thread `(b, o)` loops over `k` reading `X[b][k]` (the same address for all `o` in a warp row: a broadcast) and `W[o][k]` (stride `in_f` between neighbouring lanes if `o` is on `x`: uncoalesced). The L1 absorbs some of it, but every FMA still costs two global loads.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `2 * batch * in_f * out_f` FLOP. Global loads: `2 * in_f` per output, mostly cache hits but limited by the load units and by sector inefficiency on `W`.

## Approach 2: 16x16 tiles in shared memory
### Intuition
A block computes a 16x16 tile of `Y`. For each 16-wide slice of `k` it loads a tile of `X` and a tile of `W` with coalesced reads (both are contiguous along `k`), stores the `W` tile transposed (with one column of padding against bank conflicts), synchronizes, accumulates 16 FMAs and moves on. Bias and ReLU are applied once at the end. Out-of-range elements are loaded as zero so the sizes need not be multiples of 16.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Global loads drop by a factor of 16 (each loaded element serves 16 FMAs); shared memory `16*16*4 + 16*17*4` bytes per block. A larger tile or register blocking (as in the matmul puzzles) would go further.

## Performance on your GPU
```perf-table
```
batch 2048, in 1024, out 2048: 8.6 GFLOP, all of `X` and `W` (16 MB) fits in the L2. Measured: tiled 2.439 ms (about 3.3 TFLOP/s) against 14.627 ms (0.6 TFLOP/s) for the direct kernel, 6.0x slower. A 16x16 tile is a modest tiling; cuBLAS reaches 20+ TFLOP/s with register tiles and tensor cores (see GEMM, Medium).

## Common mistakes
- **Using `W[k][o]`** (treating `W` as `in_f x out_f`): reads the wrong elements. *Wrong Answer*.
- **Applying ReLU before adding the bias**: *Wrong Answer*.
- **Tile loop without a guard on `k`**: reads past the row end when `in_f` is not a multiple of 16 (garbage or other rows added). *Wrong Answer*, *Memory Error*.
- **`__syncthreads()` missing between the accumulation and the next tile load**: *Race Detected*.
- **Early `return` of out-of-range threads before the barrier**: undefined behaviour or a hang. Load zeros and guard only the final store.

## Going further
Frameworks fuse `linear + bias + activation` as a GEMM epilogue (cuBLASLt, CUTLASS epilogue visitors), and for tiny batches the layer is bandwidth-bound on `W` and degenerates into GEMV (Problem 27). The next problems in this track build the general GEMM and its tensor-core variant.
