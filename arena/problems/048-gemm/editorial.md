## Overview
GEMM, `C = alpha * A * B + beta * C`, is the most optimised kernel in computing, and writing one teaches almost every GPU optimisation: tiling for reuse, coalescing, bank conflicts, register blocking, occupancy versus registers. It builds directly on [Puzzle 15](#/puzzles/p15_matmul_naive) and [Puzzle 16](#/puzzles/p16_matmul_tiled); this problem pushes the tiled idea one level further and shows why the puzzle's version leaves most of the GPU idle.

The arithmetic is `2 * M * N * K` flops on `M*K + K*N + M*N` numbers: for a 2048-cubed problem that is 17 GFLOP on 48 MB of data, an arithmetic intensity of hundreds of flops per byte, so a good kernel is **compute-bound** and the question is how close you get to the FP32 peak (about 44 TFLOP/s by spec on this card). A kernel is held back by whatever issue slots it spends on *anything but FMAs*: global loads, shared-memory loads, address arithmetic, barriers.

The BLAS epilogue has a subtle rule: if `beta == 0`, `C` is *write-only*. Computing `alpha * acc + beta * C` with `beta = 0` returns NaN if `C` contained NaN, and the tests make `C` full of NaN to catch it.

## Approach 1: one thread per output
### Intuition
Thread `(i, j)` runs the whole `k` loop, reading `A[i][k]` and `B[k][j]` from global memory. Consecutive threads (consecutive `j`) read consecutive elements of `B` and the same element of `A`, so the accesses are well formed, and the L1/L2 caches absorb the re-reads.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `2MNK` flops, but **two loads per FMA**: the kernel is bound by load/store throughput of the L1, not by the FP32 units, and every element of `A` and `B` is requested `N` or `M` times from the cache. It reaches 2786 GFLOP/s, about 6% of the peak.

## Approach 2: 16 x 16 shared-memory tiles
### Intuition
The tiled matmul of the puzzles. A 16 x 16 block cooperatively loads a 16 x 16 tile of `A` and of `B` into shared memory, every thread does 16 FMAs from them, then the block moves to the next tile along `K`. Each global element is loaded `K/16` times fewer. Edge tiles are zero-filled so any `M, N, K` works.

### Implementation
```include cuda/alt_tiled16.cu
```

### Complexity
- Global traffic drops 16x, but the inner loop does **two shared-memory loads per FMA** (`As[ty][k]` and `Bs[k][tx]`): the shared-memory pipe, not the FMA pipe, is the limit. 3407 GFLOP/s, a 30% gain over the direct kernel.

## Approach 3: 128 x 128 tiles with 8 x 8 register blocking
### Intuition
Raise the FMA : load ratio by making each thread compute a **patch of outputs**. A thread that owns an `8 x 8` patch loads 8 values of `A` and 8 of `B` per `k` step from shared memory and performs 64 FMAs on them: 4 FMAs per load instead of 0.5. The block of 256 threads (16 x 16) then covers a `128 x 128` tile. Details that matter:
- the `A` tile (128 x 8) is stored **transposed** (`As[k][m]`) so the 8 values a thread needs for one `k` are adjacent; its rows are padded by 4 floats so the transposing stores do not all hit the same banks;
- a thread's 8 rows are two groups of 4 (`ty*4 + 0..3` and `64 + ty*4 + 0..3`), so every shared-memory read is a `float4` and the lanes of a warp read either the same address (broadcast) or 16 distinct, conflict-free ones;
- the accumulators (64 floats) live in registers, `__launch_bounds__(256)` keeps register use under control, and the whole `k` loop is unrolled;
- global loads are scalar and guarded (zero outside the matrices) so `M, N, K` need not be multiples of anything; the epilogue guards every store and **does not read `C` when `beta == 0`**.

### Implementation
```include cuda/solution.cu
```

### Complexity
- `2MNK` flops; global traffic `K/128` times the data per tile, i.e. about 1/64 of the direct kernel's; **0.25 shared-memory values read per FMA** (16 values for 64 FMAs, as four `float4` loads). 21732 GFLOP/s on the 2048-cubed problem, about half of the peak: the remaining gap is what cuBLAS closes with double-buffered loads (`cp.async`), larger per-thread tiles and instruction scheduling tuned per architecture.

## Performance on your GPU
```perf-table
```
2048 x 2048 x 2048: the solution takes 0.791 ms (21732 GFLOP/s); the 16 x 16 tiled kernel 5.042 ms (6.4 times slower) and the direct kernel 6.167 ms (7.8 times slower). On the awkward 4000 x 1500 x 2500 problem the solution takes 1.454 ms (20632 GFLOP/s), so the guards for partial tiles cost very little. The harness restores `C` between timed calls, outside the timed region, so repeated application of `beta` does not drift.

## Common mistakes
- **Reading `C` when `beta == 0`** (`alpha * acc + 0 * C`): NaN in `C` becomes NaN in the result (*Wrong Answer* on the NaN test).
- **Unguarded tile loads** when `K` is not a multiple of the tile (reading the next row's elements, or past the array): *Wrong Answer*, or *Memory Error* from the sanitizer on `K = 5` and `K = 131`.
- **Unguarded stores in the epilogue** for partial tiles: writing into the next row or past `C` (*Wrong Answer* via the output canary, or *Memory Error*).
- **Forgetting `alpha`** in one of the two epilogue branches (*Wrong Answer*).
- **A missing `__syncthreads()`** after the compute loop, before the next tile overwrites shared memory (*Wrong Answer* or *Race Detected*).
- **Mixing up the register patch** (using the same rows of the `A` tile for both 4-row groups): *Wrong Answer*.
- **32-bit index overflow**: `i * K + k` in `int` is fine at these sizes, but once `M * K` approaches 2^31 it wraps (a *Memory Error* or silent garbage). Cast to `size_t` before multiplying, as the code does.

## Going further
- [Batched Matrix Multiply](#/arena/batched-matmul) takes this kernel to many small matrices; [FP16 Matrix Multiply (Tensor Cores)](#/arena/matmul-fp16) replaces the FMAs by tensor-core MMAs and runs about 3 times faster than this kernel on this card.
- The next steps up the ladder: warp-level tiling (each warp owns a 64 x 32 patch), double-buffering global->shared with `cp.async` so loads overlap compute, vectorised `float4` global loads (when the dimensions allow), and split-K for skinny problems. CUTLASS is a template library that exposes exactly these knobs, and cuBLAS selects among hundreds of tuned kernels by shape.
