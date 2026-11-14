## Overview
Modern GPUs hide a second processor inside every SM: the **tensor cores**, which multiply small matrix tiles (for fp16 inputs, 16 x 16 x 16 per warp-wide operation) with a throughput many times that of the ordinary FP32 pipes. Mixed-precision training and inference run on them: inputs in half, products accumulated in float. This problem is a full-size GEMM on that hardware. It extends [Puzzle 23](#/puzzles/p23_wmma_gemm), which gives you the WMMA API for one tile per warp, to the part the puzzle skipped: **making it fast and general**, with shared-memory staging, several accumulators per warp and arbitrary `M, N, K`.

Two precision rules are tested. First, accumulate in `float`: a half accumulator rounds after every `+=` (ulp 1 once the sum reaches 1000), and the long-`K` test with 8,192 positive terms shows it. Second, the output rounds once to half: the tolerance (`1e-3 + 2e-3 * |expected|`) allows a couple of half ulps, so FMA order does not matter.

## Approach 1: ignore the tensor cores
### Intuition
Convert half to float on the fly and use the 16 x 16 shared-memory tiled SGEMM of [GEMM](#/arena/gemm), rounding to half at the end. Correct on any GPU, trivially general.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `2MNK` flops on the FP32 pipes at about 3.4 TFLOP/s (the tiling is the simple one), plus a half-to-float conversion per element. The tensor cores are idle.

## Approach 2: one warp per 16 x 16 output tile
### Intuition
The most direct tensor-core kernel: a block of one warp owns one `16 x 16` tile of `C`, and for each step of 16 in `K` loads the `A` piece and the `B` piece (through shared memory, zero-filled outside the matrices so any size works), does one `mma_sync`, and in the end stores the float accumulator through shared memory as half.

### Implementation
```include cuda/alt_warp_tile.cu
```

### Complexity
- Each warp re-reads its whole row panel of `A` and column panel of `B` from global memory; neighbouring warps read the same panels. There is no reuse, a barrier-free but latency-bound loop with one MMA per ~two dozen instructions. The tensor cores are used, but at a fraction of their rate.

## Approach 3: block tiles, warp tiles, several accumulators
### Intuition
Apply the GEMM recipe, one level up:
- a block of 256 threads (8 warps, arranged 2 x 4) computes a **128 x 128** tile of `C` and marches over `K` in steps of 32; the `A` tile (128 x 32) and `B` tile (32 x 128) live in shared memory, padded by 8 halves per row so `load_matrix_sync` does not suffer bank conflicts (`LDA = 40`, `LDB = 136`, keeping 32-byte alignment);
- each warp owns a **64 x 32** patch = 4 x 2 accumulator fragments, so every `A` fragment loaded from shared memory feeds 2 MMAs and every `B` fragment feeds 4;
- tiles move global -> shared in 16-byte chunks (8 halves) when the row length is a multiple of 8 and with guarded scalar loads otherwise; chunks outside the matrices are zero-filled, so the same code handles any `M, N, K`;
- the epilogue stages every float fragment in a per-warp shared buffer (reusing the tile memory), converts to half and writes with a bounds check.

### Implementation
```include cuda/solution.cu
```

### Complexity
- `2MNK` flops at 62865 GFLOP/s on the 2048-cubed problem. Global traffic is `K/128` times each matrix. This is about 17 times the rate of the CUDA-core kernel, but still short of the tensor-core peak of this GPU: hitting that takes multi-stage `cp.async` pipelines and bigger warp tiles (as in CUTLASS), which would double the complexity of the code.

## Performance on your GPU
```perf-table
```
2048 x 2048 x 2048: the solution takes 0.273 ms (62865 GFLOP/s). The warp-per-tile kernel takes 1.304 ms (4.8 times slower, 13179 GFLOP/s) and the FP32 kernel 4.807 ms (17.6 times slower). The second test (4096 x 2048 x 1000) has `K` not a multiple of 16 and shows the same ranking: 0.270 ms for the solution against 4.686 ms for the CUDA-core version.

## Common mistakes
- **Accumulating in half** (a `fragment<accumulator, 16,16,16, __half>`): the sum of 8,192 positive terms loses its low bits (*Wrong Answer* on the long-`K` test; the short tests pass).
- **Not zero-filling the tile outside the matrices** when `K` is not a multiple of the chunk: the loads read the next row's elements or run past the end of the array (*Memory Error* from the sanitizer; the outputs may even look right) and stale shared-memory data is multiplied in (*Wrong Answer*).
- **Vector (16-byte) loads on rows whose length is not a multiple of 8**: misaligned addresses (*Runtime Error*) or reading past the matrix (*Memory Error*). Use the vector path only when `K % 8 == 0` (for `A`) and `N % 8 == 0` (for `B`).
- **Storing the whole 16 x 16 fragment without bounds checks** at the right/bottom edges (*Wrong Answer* from the output canary, or *Memory Error*).
- **Missing barriers** around the shared tiles: one before the MMAs read them, one before the next iteration overwrites them (*Wrong Answer*, *Race Detected*).
- **WMMA pointer alignment**: `load_matrix_sync` needs 32-byte aligned addresses and a leading dimension that is a multiple of 8 halves; an odd row padding gives a crash or wrong data.

## Going further
- Real kernels use the lower-level `mma.sync` PTX instructions with `ldmatrix`, `cp.async` multi-stage pipelines and swizzled shared-memory layouts to avoid bank conflicts without padding; CUTLASS builds all of these from templates. On Hopper the warp-group `wgmma` and TMA replace most of them.
- The same recipe covers bf16, int8 (with int32 accumulation: see the quantisation problems), and TF32 for float inputs. [GEMM](#/arena/gemm) and [Batched Matrix Multiply](#/arena/batched-matmul) are the FP32 versions of this problem.
