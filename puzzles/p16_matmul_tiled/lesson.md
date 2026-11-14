# Puzzle 16: Tiled Matrix Multiply

## What you will be able to do

Use shared memory so that a block loads each number from global memory once, and say how much that helps, using measured numbers.

## See it

**Matrix multiply** computes C = A × B. Each entry of C is the **dot product** of a row of A and a column of B: multiply the pairs, then add.

In the naive [[kernel]] from puzzle 15, every [[thread]] reads its whole row and column from [[global memory]]. Neighbouring threads read many of the same numbers.

A **tile** is a small square piece of a matrix. In the tiled kernel, a [[block]] loads one tile of A and one of B into [[shared memory]]. All its threads then read from there.

The picture counts the memory requests of both kernels with a small **cache**: a fast memory that keeps copies of recently used data. The counts are simulated, not measured.

```viz
{"type": "tile-walk", "title": "Naive and tiled matrix multiply, with a simulated cache", "n": 8, "tile": 4, "line": 4, "cacheLines": [2, 4, 8, 16, 32], "defaultLines": 4}
```

Step through it. In this simulation the tiled kernel makes a quarter of the requests.

With 4 cache lines, the simulated naive kernel has {{cache_sim.by_cache_lines.4.naive.misses}} [[cache miss|misses]] and the tiled kernel has {{cache_sim.by_cache_lines.4.tiled.misses}}. With 8 lines, both have {{cache_sim.by_cache_lines.8.naive.misses}}.

## The idea

A **cache hit** is a read whose data is already in the cache. A **cache miss** is a read that must go to the next level.

A real GPU has a large **L1 cache** next to the cores. The chart shows the puzzle's own kernels, measured on the {{times.machine.gpu}}.

```viz
{"type": "chart-measured", "title": "Time of one 1024 x 1024 x 1024 multiply", "data": "times", "relativeTo": "tiled", "note": "L1 off means loads were not allowed to use the L1 cache."}
```

The naive kernel took {{times.series.naive.value / times.series.tiled.value : 2}} times as long as the tiled kernel. With the L1 cache off, it took {{times.series.naive_nol1.value / times.series.tiled.value : 1}} times as long.

The profiler explains it. The naive kernel's loads hit the L1 cache {{profile.rows.naive.l1_hit_pct : 0}} percent of the time. The L1 cache already did much of the sharing that tiles do by hand.

What tiling does change is the number of load instructions: {{profile.rows.naive.global_ld_instructions / 1000000 : 1}} million for the naive kernel and {{profile.rows.tiled.global_ld_instructions / 1000000 : 1}} million for the tiled one. That is 16 times fewer, the tile width, on the real run.

On the {{times.machine.gpu}} tiling is a modest gain. Other GPUs may differ.

## The code you need

A block of 16 × 16 threads computes a 16 × 16 piece of C, one tile along K at a time. Each thread loads one element of each tile, then does 16 multiply-adds from shared memory.

```cuda compile
__global__ void skeleton(float* C, const float* A, const float* B, int M, int N, int K) {
    __shared__ float As[TILE][TILE];   // one copy per block
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc = 0.0f;                  // outside the loop
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        // 1. As[ty][tx] = A[row][t*TILE + tx], Bs[ty][tx] = B[t*TILE + ty][col]
        __syncthreads();   // the tiles are complete
        // 2. acc += As[ty][k] * Bs[k][tx] for k = 0 .. TILE-1
        __syncthreads();   // everyone has finished reading
    }
}
```

The loop needs two [[barrier|barriers]]. The first makes the tiles complete before anyone reads them.

The second stops a fast thread from overwriting a tile that a slow thread is still reading. Try it.

```viz
{"type": "race", "title": "Why the second barrier is needed", "vars": {"As0": 1, "slow": null, "fast": null},
 "threads": [{"name": "slow thread", "steps": [{"text": "slow = As[0]   (reads the current tile)", "do": "slow = As0"}, {"barrier": true}]},
             {"name": "fast thread", "steps": [{"text": "fast = As[0]   (reads the current tile)", "do": "fast = As0"}, {"barrier": true}, {"text": "As[0] = next tile's value (2)", "do": "As0 = 2"}]}],
 "orders": [{"name": "fast thread runs ahead", "order": [1, 1, 1, 0]}],
 "check": {"expr": "slow == 1", "good": "the slow thread read the current tile.", "bad": "the fast thread overwrote the tile before the slow thread read it."}}
```

The harness defines `TILE` as 16 and launches `dim3(TILE, TILE)` threads per block. Thread `(tx, ty)` computes `C[blockIdx.y*TILE + ty][blockIdx.x*TILE + tx]`.

**Edges.** If `M`, `N` or `K` is not a multiple of 16, some tile elements lie outside the matrix. Load `0.0f` for them (check A and B against their own bounds), and guard only the final store.

## Your task

Implement `matmul_tiled(float* C, const float* A, const float* B, int M, int N, int K)`. It has the same signature and result as puzzle 15, but it must use `__shared__` and `__syncthreads()`. Without them your score is halved.

- Row-major floats: A is M × K, B is K × N, C is M × N.
- Tests: 16 cubed, 33 × 47 × 29, 128 × 96 × 64, 512 cubed, and a timed run at 1024 cubed. Tolerance: `atol` 1e-3, `rtol` 1e-4.
- The timed run compares you with the reference. Gold: within 15 percent. Silver: within 60.
- The naive kernel from puzzle 15 took {{sizes.rows.1024.ratio_naive_over_tiled : 2}} times the reference time in the same measurement, which is silver.

## Common mistakes

- **Returning early for threads outside the matrix.** They skip the barriers. The output is wrong or the run hangs. Load `0.0f` instead.
- **Only one barrier.** Small tests may still pass. [[compute-sanitizer]] reports a "Potential WAR hazard" (write after read) and you lose the sanitizer points.

:::details Going deeper
A 16 × 16 tile still leaves each thread with one multiply-add per two shared-memory reads. The usual next step is for each thread to compute a small block of outputs from values kept in [[register|registers]]. Vectorized loads and tensor cores come after that.

The CUTLASS documentation describes the layers of tiling that production matrix multiply kernels use.
:::
