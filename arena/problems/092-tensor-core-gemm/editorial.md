## Overview
The tensor cores are matrix-multiply units inside every SM. A warp hands them a 16 x 16 tile of `A` and a 16 x 16 tile of `B` (half precision) and an accumulator tile (float), and gets `D = A·B + C` back from one instruction family, at several times the rate of the ordinary FP32 pipes. [Puzzle 23](#/puzzles/p23_wmma_gemm) shows one warp, one tile; [FP16 matmul](#/arena/matmul-fp16) turns that into a tiled, general GEMM with the WMMA API and a half-precision output. **This problem asks for a float output and goes one level lower**, so the editorial concentrates on what is new:

- **float in, float out of the accumulator**: nothing is rounded to half at the end. The result is compared with an absolute `1e-3` plus relative `1e-4` tolerance, which float summation in any order meets and half accumulation (rounding after every addition) misses by a mile. The tests with all-positive values and `K` = 4,096 and 8,190 have sums above 1,000 where a half has a spacing of 1.
- **the layout below WMMA**: the `mma.sync.m16n8k16` instruction, `ldmatrix`, and `cp.async` are what WMMA is built from, and what CUTLASS uses.
- **pipelining**: overlapping the global-memory loads of the next k-tile with the math on the current one, and what limits it (shared memory per block, which decides how many blocks fit on an SM).
- **ragged shapes**: `cp.async` needs 16-byte aligned rows, i.e. `K % 8 == 0` and `N % 8 == 0`. Everything else needs a slower path that is still exactly right.

## Approach 1: one warp per 16 x 16 tile, no sharing
### Intuition
Each warp computes a 16 x 16 tile of `C` with `wmma::mma_sync`, walking along `K` in steps of 16. Fragments come from a tiny per-warp staging buffer in shared memory, filled with guarded loads (zero fill past the matrix edge), so any `M, N, K` works. Nothing is shared between warps: every warp fetches its own row panel of `A` and column panel of `B` from global memory.

### Implementation
```include cuda/naive.cu
```

### Complexity
`2MNK` flops, but each element of `A` is loaded `N / 16` times and each of `B` `M / 16` times from L2, and each tile pair needs a barrier-free but latency-bound round trip (copy, wait, `load_matrix_sync`, `mma_sync`). 10.5 ms for 4096^3, about 13 TFLOP/s (the register-blocked FP32 kernel of the [GEMM](#/arena/gemm) problem reaches 21.7), 6x slower than the best tensor-core kernel here: the matrix units are idle most of the time, waiting for the copies.

## Approach 2: WMMA with shared-memory tiles (the matmul-fp16 recipe)
### Intuition
A block computes a 128 x 128 tile of `C`, staging 128 x 32 and 32 x 128 tiles of `A` and `B` in shared memory; 8 warps arranged 2 x 4 each own 64 x 32 = 4 x 2 accumulator fragments, so one fragment loaded from shared memory feeds 2 to 4 MMAs. Rows are padded by 8 halves against bank conflicts and copied in 16-byte chunks when the row length allows. The output is float, so the epilogue stores float fragments through a shared staging area with bounds checks.

### Implementation
```include cuda/alt_wmma_tiled.cu
```

### Complexity
Global traffic is cut by the tile size; 1.92 ms for 4096^3 = 71.5 TFLOP/s. The remaining cost is that this kernel loads each tile with ordinary loads into registers and then stores it to shared memory (a warp waits for the data), and that WMMA fragments are opaque: the library decides how a fragment is loaded.

## Approach 3: `mma.sync` + `ldmatrix` + `cp.async`
### Intuition
The same tiling, with three changes in how data moves.

**1. Fragments by hand.** `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` multiplies a 16 x 16 half tile by a 16 x 8 half tile into a 16 x 8 float tile. The register layout is fixed by the hardware: with `g = lane / 4` and `t = lane % 4`, a thread holds `A[g][2t..2t+1]`, `A[g+8][2t..2t+1]`, `A[g][2t+8..2t+9]`, `A[g+8][2t+8..2t+9]` (four registers of two halves), `B[2t..2t+1][g]` and `B[2t+8..2t+9][g]` (two registers), and the accumulator `C[g][2t..2t+1]`, `C[g+8][2t..2t+1]` (four floats). `ldmatrix.x4` loads four 8 x 8 half matrices from shared memory in one instruction: every lane supplies the address of one 16-byte row and receives the right elements in the right registers. The `.trans` variant transposes each 8 x 8 matrix while loading, which is how `B`, stored row-major (k, then n), becomes the "column" operand the instruction wants. Shared rows are padded to 80 and 272 bytes so that the eight rows of each `ldmatrix` phase fall into different banks.

**2. Asynchronous copies.** `cp.async.cg.shared.global` copies 16 bytes straight from global to shared memory without a register and without stalling the warp. Out-of-range chunks use the zero-fill form (source size 0), so ragged edges cost nothing extra.

**3. A pipeline.** While the warps run MMAs on tile `t`, the copies for tile `t + 1` are in flight (`commit_group` after issuing, `wait_group` + `__syncthreads()` before use). With `STAGES` buffers, the tile being refilled is the one consumed `STAGES - 1` iterations ago, which the barrier at the top of the loop guarantees is no longer being read.

If `K` or `N` is not a multiple of 8 the rows are not 16-byte aligned and `cp.async` cannot be used; the same kernel is instantiated with ordinary guarded element copies (`VEC = false`), correct for every shape but slower, because the copies are blocking loads (not measured separately). The tests with `K = 8190`, `N = 4097` and `17 x 19 x 23` run that path; the benchmarks (`K` and `N` multiples of 8) use the fast one.

### Implementation
```include cuda/solution.cu
```

### Complexity
Same `2MNK` flops, 1.80 ms for 4096^3 = **76.5 TFLOP/s** (71 TFLOP/s on 4096 x 2048 x 1000), 7 to 14% better than the WMMA version and 3.5x the FP32 kernel of [GEMM](#/arena/gemm). We did not profile the kernel, but the measured effect of the pipeline depth is instructive: **2 stages beat 3 and 4 stages** (76.6 against 66.4 and 66.7 TFLOP/s). The block's shared memory is `STAGES * (128 * 40 + 32 * 136) * 2` bytes = 37.9 KB with 2 stages and 56.8 KB with 3; an SM has about 100 KB, so two blocks (16 warps) fit with 2 stages and only one (8 warps) with 3 or 4. At this problem size the second resident block hides latency better than the deeper pipeline of a single block. On a GPU with more shared memory, or a different tile, the answer can differ; this is a measured result for this card, not a rule. We did not compare against the datasheet peak for this GPU; the figure for half inputs with float accumulation on GeForce cards is lower than the headline tensor-core number (which assumes half accumulation or sparsity), and the kernel is probably within a modest factor of it.

## Performance on your GPU
```perf-table
```
The tensor-core versions are 5 to 6 times faster than the one-warp-per-tile kernel and close to each other: the work is the same, and the choice between WMMA and `mma.sync` buys control (layouts, pipelining, occupancy), here 7 to 14 percent.

## Common mistakes
- **Accumulating in half** (a `__half` accumulator fragment or the half-accumulate form of `mma`): rounding after every addition. Wrong Answer already on the first ragged test (3 of 17 pass), because even `K = 23` sums of values in [-1, 1] drift beyond `1e-3`. The long positive sums (`K = 4096`) are where it is off by whole units.
- **Rounding the float result to half before storing** (`float -> half -> float`): Wrong Answer from the first test with a longer sum (5 of 17 pass).
- **Fragment layout mistakes**: loading `B` without `.trans` (Wrong Answer on Example 1), swapping the order of the four `ldmatrix` matrices for `A` (Wrong Answer from the first test with `K > 16`: 3 of 17), or running only one 16-wide k step per 32-wide tile (also 3 of 17).
- **Vector path on ragged rows**: using `cp.async` (or `float4` loads) when `K` or `N` is not a multiple of 8 reads from misaligned addresses: Runtime Error on Example 1 (a 2 x 2 x 3 problem). Storing with `float2` when `N` is odd: Runtime Error on the first odd-`N` test (3 of 17).
- **Ignoring the tails**: `numk = K / BK` rounds down and drops the last k-tile (Wrong Answer on Example 1); zero fill that is not zero (a `cp.async` that always copies 16 bytes and reads the clamped address) puts a copy of the first element into the padding, Wrong Answer at the first test with a partial tile on the fast path (9 of 17 pass); the fallback path without a `K` guard reads the next row's data and multiplies it by zero-filled `B`: the answers are right (17 of 17) but the verdict is **Memory Error** because the read is out of bounds.
- **Pipeline races**: no `cp.async.wait_group` before reading, or no barrier at the top of the loop before refilling a buffer. These are timing races; here they gave Wrong Answer on the first test big enough to run several k-tiles (8 and 6 of 17 pass) and `compute-sanitizer --tool racecheck` flags them, but a race's verdict is not guaranteed to be the same on another run or GPU.

## Going further
- **More stages, bigger tiles, warp specialization.** CUTLASS and cuBLAS choose per shape among 128 x 256 and 256 x 128 tiles, 3 to 5 stages, and (on Hopper) `wgmma` with TMA copies and producer/consumer warps. The 2-vs-3 stage result above is exactly the kind of trade-off they search over.
- **Swizzled shared memory** instead of padding keeps tiles dense (more tile per KB), which changes the occupancy calculation above.
- **Other precisions** use the same skeleton: [INT8 GEMM](#/arena/int8-gemm) (`m16n8k32`, int32 accumulators), bf16, TF32, fp8; fused epilogues (bias, activation, quantization) are what makes tensor-core GEMM useful inside a network ([Fused Linear Cross-Entropy](#/arena/fused-linear-cross-entropy) shows a fused reduction epilogue with FP32 cores).
