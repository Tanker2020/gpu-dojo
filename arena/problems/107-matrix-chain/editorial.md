## Overview
Two ideas compose here. First, an **algorithmic** one that lives on the host: matrix multiplication is associative, so choosing the parenthesization with a small dynamic program can remove almost all of the work. Second, a **memory-management** one: when the inputs do not fit, the evaluation order and the lifetime of every device buffer decide whether the program fits at all. The GPU kernel is the third, best-understood part.

## Clarifying the requirements
- *Cost model:* multiplying `p x q` by `q x r` costs `p·q·r` multiply-adds. For the benchmark chain (dims `2048, 32, 256, 1536, 1024, 256, 1536, 2048, 1024, 2048, 1536, 1536, 1024, 32, 1024, 1536, 1024, 32, 2048, 1536, 32`) the best order takes **0.75 G multiply-adds, multiplying left to right takes 48.2 G**: a factor of 64.
- *What dominates the best design?* Transfers. The inputs are 94 MB; pageable PCIe runs at **17.9 GB/s (measured)**, i.e. 5.3 ms. The 0.75 G multiply-adds (1.5 GFLOP) are about 1 ms of GPU time for a decent kernel.
- *Which limits bind?* The 64 MB device budget is smaller than the 94 MB of input: you cannot upload everything first. `h2d ≤ 1.01 ×` input means each matrix goes up exactly once.

## Design 1: Left to right
```include cuda/naive.cu
```
Upload matrix 0, then repeatedly upload the next one, multiply, and free both operands. It fits in memory easily (at most three live matrices, 42 MB peak at 2048 x 2048 intermediates) but it ignores the shapes, so it executes 48 G multiply-adds with a simple 32 x 32 shared-memory GEMM: about 42 ms.

## Design 2: Dynamic-programming order and a memory-aware evaluation
```include cuda/solution.cu
```
1. **Order:** the textbook interval DP, `cost[i][j] = min over m of cost[i][m] + cost[m+1][j] + d[i]·d[m+1]·d[j+1]`, O(k³) = trivial on the host. It yields a split table that defines a binary tree.
2. **Evaluation:** recursion over the tree. A leaf is uploaded only when reached; a node multiplies its two children and frees both immediately. At a node, one child's result stays alive while the other is computed, so the order of the two children matters. A second small DP computes the peak footprint of each subtree (`need[i][j]`) for both orders and picks the cheaper. Peak device memory in the benchmark: 13 MB, far below the 64 MB budget.
3. **Kernel:** a 64 x 64 block tile (K consumed 16 at a time), 256 threads, each computing a 4 x 4 register tile; the A tile is stored transposed in shared memory so the inner loop reads rows. All loads and stores are guarded, so any dimension works.

## Resource & performance analysis
```perf-table
```
Design 2 takes about **9.2 ms** and Design 1 about **42 ms** (4.6x). Of Design 2's time, ~5.3 ms is the 94 MB upload at the measured pageable rate, plus 39 `cudaMalloc`/`cudaFree` pairs (about 1 ms per large pair) and the multiplications: the program is close to transfer-bound. Design 1 performs 64x the arithmetic, but its 96 GFLOP at ~2.5 TFLOP/s of a simple tiled kernel is 42 ms: the order gives a factor of 64 in arithmetic, partly given back by the transfers that both designs share.

## Trade-offs and alternatives
- **Buffer pool:** 39 allocations is a visible cost (a `cudaMalloc` of a few MB is hundreds of microseconds). A bump allocator over one pre-allocated arena, or a size-bucketed free list, removes it; see [problem 109](#/arena/buffer-pool).
- **Overlap:** uploading the next leaf on a second stream while the current product runs hides the kernel entirely; the kernel is already shorter than the upload, so the gain is at most the 1-3 ms of kernel time.
- **Order optimality vs memory:** the cheapest tree in flops may need more memory than another tree; here both fit. A real system minimizes cost subject to the memory limit.
- **Reuse of the same shapes:** if the same chain is multiplied repeatedly with different data, compute the order once and keep device buffers allocated (a Design-problem version of this task).

## Common mistakes
- Uploading all matrices first: **Resource Limit Exceeded** (`device_bytes_peak`, 94 MB of inputs against 64 MB).
- Forgetting to free operands after a product (a "leak until the end" design): **Resource Limit Exceeded** if it passes the budget during the run, **Memory Leak** if it is still allocated at the end.
- Using `p·r` instead of `p·q·r` in the DP (or the wrong dims index `d[m+1]`): a suboptimal order, still correct, but a **slow/very slow** tier.
- GEMM tile loads without guards for dimensions that are not multiples of the tile (5, 33, 65 in the tests): **Wrong Answer** or a **Memory Error**.
- Mixing up row-major and the dims convention (`d[i]` rows of matrix `i`, `d[i+1]` columns): **Wrong Answer** on Example 1 already.
- Re-uploading a leaf that is needed twice: **Resource Limit Exceeded** (`h2d_bytes`); in a chain every matrix appears exactly once.

## Going further
The matrix-chain DP is a classic from algorithms courses; frameworks such as NumPy's `multi_dot` and einsum path optimizers use the same idea for tensor contractions. On the GPU side, look at how cuBLAS and CUTLASS tile GEMM for the memory hierarchy, and at problems [48](#/arena/gemm) and [92](#/arena/tensor-core-gemm).
