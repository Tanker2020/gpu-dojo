## Overview
Mean squared error is a **sum reduction with a fused map**: `sum((p - t)^2) / N`. It is [Dot Product](#/arena/dot-product) with `(p - t)^2` in place of `p * t`, and the same two lessons apply: the kernel is purely memory-bound (8 bytes read per element, one flop-ish), so the goal is to read each input exactly once at full DRAM speed, and the interesting part is how the per-block partial sums get combined. If you have done [Puzzle 18](#/puzzles/p18_reduce_sum), the reduction itself is familiar. What is specific here is numerical: the mean is a loss value, and **two innocent-looking rewrites are wrong** (see the mistakes below): accumulating in a single float with one atomic per element, and expanding the square.

## Approach 1: map into a temporary, then reduce
### Intuition
The two-step version you would write after the puzzles: a kernel `tmp[i] = (p[i] - t[i])^2`, then a standard reduction of `tmp` (shared-memory tree per block, one `atomicAdd` of the scaled block sum into `out`). Each step on its own is simple and correct.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `O(N)`, span `O(log N)`. Traffic: step 1 reads 8 and writes 4 bytes per element, step 2 reads 4: **16 bytes per element** against the minimum 8, plus an `N`-float temporary. It is also one atomic per 256-element block (about 150,000 of them), which is negligible next to the traffic.

## Approach 2: one fused kernel, atomics per block
### Intuition
Compute the squared difference inside the reduction loop: each thread accumulates a private sum over a grid-stride loop (with `float4` loads of both arrays and a scalar tail), a warp reduces with shuffles, a block combines its 8 warps through shared memory, and ONE `atomicAdd` per block adds `partial / N` to `out`. With a fixed grid of 396 blocks (66 SMs x 6) that is only 396 atomics.

### Implementation
```include cuda/alt_atomic.cu
```

### Complexity
- **8N bytes**, one kernel and a 4-byte `cudaMemset`. The result depends on the order the atomics land, so two runs can differ in the last bits (the tolerance allows it).

## Approach 3: one kernel, last block finishes the job
### Intuition
Same fused loop, but instead of atomics every block writes its partial into a scratch array, issues `__threadfence()` so the write is visible, and takes a ticket with `atomicAdd` on a counter. The block that gets the last ticket knows every other partial has been published; it sums the 396 partials (reading them with `__ldcg`, which bypasses the non-coherent L1) and writes `sum / N` to `out`. The summation order is fixed, so the result is **bit-for-bit reproducible**. The last block also resets the counter to 0, so no `cudaMemset` is needed between calls (the counter is zeroed once, at allocation).

### Implementation
```include cuda/solution.cu
```

### Complexity
- **8N bytes**, one launch, no atomics on the data path, deterministic. In this problem the difference to Approach 2 is within noise (both are at the DRAM limit); the ticket pattern matters when you need reproducibility or when the final step is more than a sum (it is the same trick the cross-entropy and KL kernels use).

## Performance on your GPU
```perf-table
```
At N = 40,000,000 (320 MB of input, far beyond the 48 MB L2) the fused kernels take 0.500 ms, 640 GB/s counting 8 bytes per element: the DRAM limit of this card (about 672 GB/s by spec). The atomic variant is as fast (0.499 ms): 396 float atomics are free. The map-then-reduce version takes 1.177 ms, 2.4 times slower, exactly the 16 : 8 traffic ratio.

## Common mistakes
- **One `atomicAdd` per element into a float** (`atomicAdd(out, d*d/N)` in every thread): slow, and the running total quickly dwarfs the terms it adds, so every addition rounds. Already at N = 1,000,003 the relative error is 4e-4 (*Wrong Answer*); at tens of millions it is far worse. Reduce inside the block first.
- **Expanding the square**: `mean(p^2) - 2 mean(p t) + mean(t^2)` subtracts three numbers around 10^6 to get a result around 2. The "values around 1000 with spread 1" test makes this fail (*Wrong Answer*).
- **Forgetting the tail** when you read `float4` (`N % 4` elements dropped), or dividing by the rounded-down count (*Wrong Answer* on N = 3, 1023, 4097, ...).
- **Not clearing `out` before atomically accumulating into it** (*Wrong Answer*: the harness pre-fills outputs with garbage). With the ticket scheme the equivalent mistake is not re-arming the counter: the first call passes, the next ones never find a last block and never write `out` (*Wrong Answer* from the second test on).
- **A missing `__syncthreads()`** between the warp partials being written and read (*Wrong Answer*, or *Race Detected*).
- **Forgetting `__threadfence()`** before taking the ticket is a real bug that is *very* hard to hit: the last block may read a stale partial. It happens to work on this GPU in the tests, which is exactly why you should write it.

## Going further
Replace the map and you get L1 loss, Huber loss, cosine similarity, KL divergence ([KL Divergence](#/arena/kl-divergence)) and the norm of a vector; replace the final scale and you get the root mean square. Frameworks fuse such losses into the kernel that produced `pred` so the `N`-element difference never touches memory. For very large sums, accumulate in `double`, or use pairwise/Kahan summation; the grid-stride + tree structure used here is already close to pairwise and is why float is accurate enough.
