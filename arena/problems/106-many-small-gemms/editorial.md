## Overview
The arithmetic here is negligible: 10,000 products of at most 32 x 32 x 32 is a few hundred megaflops spread over a GPU that does tens of teraflops. What costs time is **overhead per operation**: every kernel launch costs a couple of microseconds of host time, and every `cudaMemcpy` call has a fixed cost on top of the bytes. The design principle of this problem is **batch everything**: one launch and a handful of copies for the whole job.

## Clarifying the requirements
- *Access pattern:* matrices are independent, with irregular sizes, packed contiguously. Matrix `i`'s location is a prefix sum over the sizes, which the host can compute from `h_dims` in microseconds.
- *What dominates cost?* I measured on this machine: **10,000 tiny kernel launches take 11.6 ms** (about 1.16 us each, even when the kernel does nothing), while the actual device work of one launch covering all matrices takes 0.22 ms (profiled). Copying 22 MB up and 11 MB down through pageable memory (17.9 / 17.3 GB/s) takes about 1.9 ms.
- *Which limits bind?* At most 12 memcpy calls (so no per-matrix copies), upload at most `1.5x` the input (room for a job table), nothing leaked.

## Design 1: One launch per matrix
```include cuda/naive.cu
```
Upload `A` and `B` once (three bulk copies in total), then loop over the matrices and launch one tiny kernel each. It is correct and within every limit, but the 10,000 launches cost far more than the work: both the CPU-side launch cost (about 2 us each in the profile) and a GPU-side gap between consecutive dependent-free but separately scheduled kernels (1.8 us of GPU time per kernel for a few hundred multiply-adds).

## Design 2: One launch for the whole batch, with a job table
```include cuda/solution.cu
```
- The host turns `h_dims` into a *job table* (`M, K, N` plus the three offsets, 24 bytes per matrix) and uploads it with the data: four bulk copies, one launch.
- The kernel runs **one block per matrix**: block `i` reads its job entry, stages `A_i` and `B_i` in shared memory and each of the 32 x 32 threads computes one output element (threads outside `M x N` idle). Using the maximum tile for every matrix wastes lanes on small matrices, but it makes the kernel simple and the whole batch takes only 0.22 ms of GPU time.
- The batch size is `count` blocks: the hardware scheduler distributes them over all SMs, which a loop of launches on the default stream cannot do.

## Resource & performance analysis
Measured end to end for `count = 10,000` (about 22 MB up, 11 MB down):
```perf-table
```
Design 2 runs in about **2.9 ms**, of which the kernel is 0.22 ms and the rest is transfers (about 2.3 ms in the profile), allocation and freeing; Design 1 takes about **23.7 ms** (8.1x slower) because of the launches. Counting bytes, Design 2 moves 33 MB at ~11 GB/s end to end, about 60% of the measured pageable rate: the program is bound by the copies.

## Trade-offs and alternatives
- **CUDA Graphs** record the 10,000 launches once and replay them with much lower per-launch cost; a good choice when the *same* sequence repeats, but here the sizes change from call to call.
- **Streams** run launches concurrently, but each launch still costs host time; they hide none of the per-launch overhead.
- **Grouping by size** (all 8x8x8 together) allows tuned kernels and no idle lanes, at the cost of a sort or bucket step on the host; it pays when sizes cluster.
- **Several matrices per block** (for the very small ones) raises utilization; a pointer-array API (like `cublasSgemmBatched`) is the library version of the job table.

## Common mistakes
- One `cudaMemcpy` per matrix (30,000 copies): **Resource Limit Exceeded** (`memcpy_calls`), and very slow.
- A loop of launches with one `cudaDeviceSynchronize` per matrix: correct but **slow** tier.
- Indexing with the wrong offset (for example using `M*N` for `A`'s offset): **Wrong Answer**, usually only from the second matrix on, which the 2-matrix example catches.
- Thread-block shape smaller than 32 x 32 with no loop over the output: **Wrong Answer** on the 32 x 32 x 32 test.
- Forgetting to free the job table (or one of the buffers): **Memory Leak**.
- Writing `C` elements for rows `>= M` or columns `>= N` (no guard): **Wrong Answer** or a write past `h_C`, caught by the bounds canary.

## Going further
Batched small GEMM is a staple of numerical libraries (cuBLAS batched routines, MAGMA's variable-size batches). Related ideas: grouped GEMM in CUTLASS/MoE kernels (problem 73, 99), CUDA Graphs for launch-bound workloads, and persistent kernels that pull work items from a queue.
