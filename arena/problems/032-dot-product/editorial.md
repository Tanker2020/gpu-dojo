## Overview
A dot product is a sum reduction with a multiply fused into the load. It reads **two** arrays (8 bytes per element) and does 2 FLOP per element, i.e. 0.25 FLOP/byte: far below what the GPU can compute, so the speed limit is DRAM bandwidth, exactly as in [Reduction Sum](#/arena/reduction-sum). The structure is the hierarchical reduction from [Puzzle 10](#/puzzles/p10_dot_product) and [Puzzle 18](#/puzzles/p18_reduce_sum): products are formed in registers (never stored), summed per thread, then per warp, then per block, then across blocks.

Two details are specific to this problem. First, *fusing* the multiply into the reduction is what makes the kernel read each input exactly once; computing `C = A .* B` into a temporary array first would triple the traffic. Second, the tolerance is relative to the sum of the *absolute values of the products*, which accepts every sensible summation tree but rejects a single float running total that collects 40 million additions.

## Approach 1: Multiply into a temporary, then reduce
### Intuition
The textbook decomposition: first an elementwise kernel `C[i] = A[i] * B[i]` (an easy, perfectly coalesced kernel), then a sum reduction of `C` that you may have already written for [Reduction Sum](#/arena/reduction-sum). Each piece is individually optimal, and the result is correct.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `N` multiplies and `N` additions, as before. But the traffic is `8N` (read A and B) `+ 4N` (write C) `+ 4N` (read C) `= 16N` bytes: twice the minimum, plus a temporary array of `4N` bytes (160 MB here) that must be allocated.
- Both kernels are individually bandwidth-bound, so the runtime is simply proportional to the bytes moved.

## Approach 2: Grid-stride loop, float4 loads, two kernels
### Intuition
1. **Per thread:** a grid-stride loop over about 1024 blocks of 256 threads. Each iteration loads a `float4` of `A` and a `float4` of `B` (32 bytes in flight per thread), multiplies and adds them into a register. This is where all the memory traffic happens, and it needs only 1024 blocks for the whole array.
2. **Per warp:** `__shfl_down_sync` combines the 32 lane sums without shared memory or barriers.
3. **Per block:** lane 0 of each warp writes to an 8-entry shared array; after a single `__syncthreads()` the first warp reduces those 8 values.
4. **Final:** a second kernel with one block adds the at most 1024 partial sums and writes `output[0]`.

The scratch buffer for the partial sums is allocated once (`static`) and reused: `cudaMalloc` is slow and synchronizes the device.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `N`, span `O(N / (blocks * threads) + log(block size))`, traffic `8 * N + 4 * blocks` bytes.
- Per-thread accumulation of ~150 products and a tree of depth log2(1024) give an error of a few ulps of the largest partial sum: far inside the tolerance.

## Approach 3: One kernel and an atomic per block
### Intuition
Same kernel body as Approach 2, but the 1024 block results are added into `output` with one `atomicAdd` each after a `cudaMemset`. No scratch buffer and no second kernel, at the price of a result that varies in its last bits between runs (the order of the atomics is not deterministic).

### Implementation
```include cuda/alt_atomic.cu
```

## Approach 4: One product per thread, an atomic per block
A direct translation of the CPU loop with no grid-stride loop: thread `i` forms one product, a shared-memory tree adds the block's 256 products, thread 0 does the `atomicAdd`. It launches 156,250 blocks and 156,250 atomics onto one address, which sounds terrible.

```include cuda/alt_thread_per_element.cu
```

## Performance on your GPU
```perf-table
```
The benchmark uses N = 40,000,000: two 160 MB inputs, far beyond the 48 MB L2. The fused grid-stride version runs in 0.503 ms (636 GB/s of the ~672 GB/s DRAM peak), the atomic-per-block variant in 0.498 ms: the second kernel of Approach 2 costs nothing measurable. The unfused naive version takes 1.043 ms, 2.1 times slower, which is exactly the extra traffic (16 bytes per element instead of 8); its reported GB/s (307) uses the minimal 8 bytes.

The surprise is Approach 4: with one product per thread and 156,250 atomics it runs in 0.502 ms, as fast as the tuned version. Each block's single atomic is issued once, at the end, and the L2 atomic unit retires it while other resident blocks are busy loading; the loads dominate. So on this GPU the grid-stride loop is not what gets you to the bandwidth limit, the number of bytes moved is. (Timing a tiny N would show the opposite: there the extra launches and atomics are not hidden.)

## Common mistakes
- **Not writing `output`**: it is uninitialized. Accumulating with `atomicAdd` without a `cudaMemset` first gives garbage (*Wrong Answer*).
- **An `atomicAdd` per element** (float): not only slow, the running total reaches ~1e7 where a float cannot represent steps of 1, so the accumulated rounding error exceeds the tolerance on the large tests (*Wrong Answer*).
- **No grid-stride loop** (each thread handles at most one element in a fixed-size grid): the 1,000,003-element test and the benchmark lose most of the data (*Wrong Answer*).
- **Forgetting the `N % 4` tail** when using `float4` loads: the last one to three products are dropped, which the all-ones test (the exact answer is `N`) and N = 257, 100,003, 1,000,003 catch (*Wrong Answer*).
- **A missing `__syncthreads()`** in a shared-memory tree: may still give the right answer on a quiet GPU, but racecheck reports the hazard (*Race Detected*).
- **Reading `float4` from a pointer you offset by one element**: misaligned vector loads fault (*Runtime Error*). Here the base pointers are 16-byte aligned, so only `float4` index `i` is safe, not `A + 1`.

## Going further
`mean-squared-error` is this kernel with `(a-b)^2` as the map, and [Reduction Sum](#/arena/reduction-sum) the one with the identity map; [Matrix-Vector Multiply](#/arena/matrix-vector) is a batch of dot products (one per row). Production code (CUB `DeviceReduce`, cuBLAS `sdot`) uses the same two-level structure with per-architecture tuning, and finishes the cross-block step either with a "last block done" counter or a deterministic second pass when bit-reproducibility matters. If you need more accuracy than float gives, accumulate each thread's partial in Kahan-compensated form or reduce in double only at the block level, and compare the cost.
