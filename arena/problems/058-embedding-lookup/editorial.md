## Overview
An embedding lookup is a **gather of rows**: output row `t` is table row `ids[t]`, with negative ids (padding) giving zeros. It does no arithmetic, so the entire cost is moving bytes: `4 * D` read and `4 * D` written per token. The table is much larger than the 48 MB L2 cache in practice, the ids are scattered, and therefore every token's row comes from a different place in DRAM. What the GPU rewards is long contiguous runs: a row of `D` floats is one, as long as the threads of a warp read it together.

So the design question is just *who copies what*:

- **Coalescing.** The 32 lanes of a warp should read 32 neighbouring floats of one row (one or a few 128-byte lines), not one float each from 32 different rows.
- **Vectorization.** A warp copying a row of 256 floats with `float4` needs only 2 loads and 2 stores per lane. This is legal only when each row is 16-byte aligned, i.e. when `D` is a multiple of 4 (the base pointers are aligned, row `v` starts at byte `16 * D/4 * v`).
- **The padding case** must not read the table, and `id` must be read once per row, not once per element.

This is the same coalescing lesson as in [Gather](#/arena/gather) and [Puzzle 7](#/puzzles/p07_blocks_2d), with the row as the unit.

## Approach 1: one thread per token
### Intuition
The most direct reading: thread `t` handles token `t` and copies its row in a loop over `d`.

### Implementation
```include cuda/naive.cu
```

### Complexity
Correct and with no wasted bytes in principle, but in iteration `d` the warp loads `table[ids[t] * D + d]` for 32 tokens: 32 different cache lines, 4 useful bytes from each. The following iteration needs the same lines again (the L1 cache saves some of it), and the stores `out[t * D + d]` are `D` floats apart. Large `D` with few tokens also leaves most of the GPU idle.

## Approach 2: one thread per output element
### Intuition
Flatten the output and give each element a thread: `e -> (t, d)` with a division, then load `ids[t]` (a broadcast within a warp) and copy one float. Consecutive threads touch consecutive floats of one row: coalesced.

### Implementation
```include cuda/alt_thread_per_element.cu
```

### Complexity
Perfect coalescing, but one scalar 4-byte load/store per thread, an integer division per element and an `ids` load per element. It is within about 1.1 times of the best kernel.

## Approach 3: one warp per token, vectorized
### Intuition
A warp reads the id once, then its 32 lanes sweep the row with `float4` (when `D % 4 == 0`) or scalars: 512 bytes per warp-wide load, no division, no per-element id loads. Warps grid-stride over the tokens; a padding id writes zeros and never touches the table.

### Implementation
```include cuda/solution.cu
```

### Complexity
`8 * T * D` bytes of traffic, one id load per row. With rows of 64 floats (256 bytes) a warp issues only 2 vector loads per row, so the kernel is a stream of independent loads, which is what DRAM wants.

## Performance on your GPU
```perf-table
```
T = 262144 tokens, D = 256 from a 205 MB table: the solution takes 0.781 ms (688 GB/s), per-element 0.844 ms and per-token 3.621 ms (4.6 times slower). T = 1,000,000 tokens, D = 64 from a 102 MB table: 0.724 ms, 0.792 ms and 3.247 ms (4.5 times slower). The figures count `8 * T * D` bytes, the unavoidable read plus write; rows of an id that repeats are served by the L2 cache, so the GB/s can come out a little above DRAM streaming speed (672 GB/s peak).

## Common mistakes
- **Reading the table for a padding id** (`table[-1 * D + d]`): out-of-bounds, or garbage in the zero row. The examples contain a `-1` id. *Wrong Answer* (with other table contents it could be a *Memory Error*).
- **Treating id 0 as padding** (`id <= 0`): row 0 is a legal row. *Wrong Answer*.
- **Using `float4` when `D` is even but not a multiple of 4** (`D = 6`, `D = 130` are tested) or for all `D`: the row is not 16-byte aligned. *Runtime Error* (misaligned address) or *Wrong Answer*. A vector loop that ignores the tail of `D = 7` is also *Wrong Answer*.
- **A wrong row offset or stride** (`id * V` or an off-by-one): *Wrong Answer*.
- **Not writing the zero row completely** (only the first element): the harness fills `out` with a recognisable pattern, so the missing zeros are reported as "never written". *Wrong Answer*.
- **Index overflow**: `id * D` with 32-bit `int` overflows once `V * D` exceeds 2^31; the constraints stay below it, but a 64-bit index is the habit to build (the table here is up to 70M floats).

## Going further
In a real model the lookup is fused with positional embeddings or a scale, tables may be sharded over several GPUs, and the backward pass is the **scatter-add** of [Scatter Add](#/arena/scatter-add) (duplicate ids make it an atomics problem). Recommender systems have tables of billions of rows and use hash tables, caching and prefetching to hide the DRAM latency of this exact access pattern. Related: [Gather](#/arena/gather), [One-Hot Encoding](#/arena/one-hot), [RoPE](#/arena/rope).
