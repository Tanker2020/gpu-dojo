## Overview
A batched matrix multiply does `C[b] = A[b] * B[b]` for many independent pairs. It is the shape of multi-head attention (`Q K^T` and `P V` for every head of every sequence), grouped convolutions and many small solves. If you have [GEMM](#/arena/gemm), the per-matrix kernel is solved; the new problem is the **batch dimension**, and the benchmark deliberately spans two regimes: 8 large matrices (1024-cubed, compute-bound) and 4096 tiny ones (64-cubed, so small that the whole job is memory-bound and launch overhead is the enemy).

Two ideas make a batched kernel good: put the batch into the **grid** (`blockIdx.z`) instead of a host loop, and pick the **tile size from the matrix size** so that a block's threads do useful work. Also use 64-bit arithmetic for the offset of matrix `b` (`b * M * K` can exceed 2^31 with a large batch).

## Approach 1: a host loop, one launch per matrix
### Intuition
You already have a single-matrix kernel; call it `batch` times with shifted pointers. For the 16 x 16 shared-memory kernel of the puzzles, that is a correct solution.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Total work is unchanged, but a launch costs a few microseconds and each launch of a 64 x 64 matrix has just 16 blocks: the GPU (66 SMs) is mostly idle, and the host spends more time issuing launches than the GPU spends computing. Fine for 8 big matrices, disastrous for 4096 small ones.

## Approach 2: the batch as `gridDim.z`
### Intuition
One launch with `gridDim.z = batch`; block `(x, y, z)` computes tile `(x, y)` of matrix `z`, with all offsets `z * M * K`, `z * K * N`, `z * M * N` computed in `size_t`. The kernel is still the 16 x 16 tiling. Blocks of different matrices fill the machine together.

### Implementation
```include cuda/alt_batched_tiled16.cu
```

### Complexity
- Same flops, **one launch**. On the 4096 small matrices this removes the launch overhead completely and the kernel becomes bandwidth-bound; on the large ones it is no faster than the loop, because each kernel was already big and the 16 x 16 tiling is slow (two shared loads per FMA).

## Approach 3: register-blocked tiles, chosen by shape
### Intuition
Use the register-blocked SGEMM of [GEMM](#/arena/gemm) (256 threads, an `8 x 8` output patch per thread, transposed padded `A` tile, `float4` shared reads) with `blockIdx.z` as the batch, and add a second instantiation: when `M < 128` or `N < 128` use a `64 x 64` tile with `4 x 4` patches. With a 128 x 128 tile a 64 x 64 matrix would waste three quarters of the block (the threads compute outputs that are not stored). The kernel is a template on the tile size, so both versions are the same code.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Large matrices: compute-bound, the same register-blocking gain as in GEMM (about 20 TFLOP/s here). Small matrices: each matrix is only 48 KB of data, so the job is a stream of 200 MB; the kernel reaches the DRAM limit.

## Performance on your GPU
```perf-table
```
Test 1 (8 matrices of 1024 x 1024 x 1024): the solution takes 0.836 ms (20560 GFLOP/s); the loop of 16 x 16 kernels takes 5.216 ms and the `gridDim.z` version 4.947 ms (both 6.2 times slower: the loop costs nothing here, the tiling is the issue). Test 2 (4096 matrices of 64 x 64 x 64): the solution takes 0.338 ms (596 GB/s, the DRAM limit), the `gridDim.z` kernel 0.606 ms (1.8 times slower) and the host loop **12.440 ms, 36.8 times slower** than the solution: 4096 launches.

## Common mistakes
- **Wrong matrix offsets**: using `M * K` for `B` (it is `K * N`), forgetting the batch offset for `C` (every matrix overwrites matrix 0), or computing `b * M * K` in 32 bits (*Wrong Answer*; *Memory Error* when the offset leaves the array).
- **Treating the batch as a loop of launches** (correct, but the 64 x 64 test takes 12 ms instead of 0.3 ms: gold is out of reach).
- **A fixed 128 x 128 tile for tiny matrices**: correct only if every guard is right, otherwise the extra rows/columns read out of bounds (*Memory Error*) or are written (*Wrong Answer*). Pick the tile size from the shape.
- **Unguarded partial tiles** (M, N, K not multiples of 8 or 128): the loads read the next row or the next matrix (*Wrong Answer*), the stores write into a neighbour (*Wrong Answer* / *Memory Error*).
- **A missing `__syncthreads()`** between consuming a shared tile and loading the next (*Wrong Answer* or *Race Detected*).

## Going further
- Attention is batched GEMM with a softmax between the two products, and FlashAttention fuses them so the `L x L` score matrix never touches memory (see the Hard-level attention problems). Libraries expose `cublasGemmStridedBatchedEx` (what this problem is) and `cublasGemmBatchedEx` (arrays of pointers, for matrices that are not evenly spaced), and "grouped GEMM" for matrices of different shapes.
- For thousands of tiny matrices (say 4 x 4 or 8 x 8), a warp or even a single thread per matrix, with the matrices kept entirely in registers, beats any tiled kernel.
