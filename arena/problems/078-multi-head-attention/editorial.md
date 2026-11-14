## Overview
"Multi-head" does not add any new mathematics to [softmax attention](#/arena/softmax-attention): a transformer layer simply runs `H` independent attention problems side by side, one per head, for each of `B` sequences in the batch. What the problem tests is the **bookkeeping around the kernel**:

- *Indexing.* The tensor is `B × H × S × d`, so the `(b, h)` slab starts at `(b·H + h)·S·d`. One grid dimension can enumerate all `B·H` pairs, and one kernel launch handles everything. Mixing up batch and head, or using the same `K` slab for every head, are the classic bugs, and the tests use shapes where `B`, `H`, `S`, `d` are all different (for example `B = 2, H = 5, S = 70, d = 128`) so that they show.
- *Padding.* Real batches have sequences of different lengths, padded to `S`. `lens[b]` says how many keys are real; the padded keys must receive weight 0 and must not enter the maximum or the normalizer. Note that `lens` is indexed by the **batch** (`bh / H`), not by the pair.
- *Parallelism.* Many heads fill the GPU by themselves (256 heads of 256 tokens is 2,048 blocks of 32 queries); few heads with a long sequence need the query-block dimension. A single grid `(query blocks, B·H)` covers both.

It builds on the tiled multiplication of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the stable softmax of [Puzzle 22](#/puzzles/p22_softmax).

## Approach 1: Three kernels over all heads, mask inside the softmax
### Intuition
Take the textbook pipeline (scores, row softmax, weighted sum) and put the `(b, h)` pair into `blockIdx.z` (or `blockIdx.y`). The scratch score tensor is `B·H·S·S` floats. The padding mask is applied in the softmax: only `j < lens[b]` takes part and the other weights are written as 0.

### Implementation
```include cuda/naive.cu
```

### Complexity
- FLOPs: `4·B·H·S²·d` (the padded keys are multiplied and thrown away).
- Memory: `B·H·S²` floats of scratch (537 MB for the first benchmark, `2 × 16 × 2048²`), written, rewritten and read again. The three kernels use the simplest thread mappings, so they also read `K` with stride `d` and run the softmax with one thread per row.

## Approach 2: One fused kernel, grid = (query blocks, B·H)
### Intuition
Exactly the fused online-softmax kernel of the single-head problem (a block owns 32 query rows, streams `K`/`V` tiles through shared memory, keeps a running maximum, sum and accumulator per row), with three changes:
1. `blockIdx.y` is the `(b, h)` pair; it offsets the four tensor pointers by `bh · S · d` floats.
2. The number of valid keys is `N = lens[bh / H]`, read once per block. The key loop runs to `N`, not to `S`, and the last tile masks `j ≥ N` with `-inf`. A short sequence therefore does proportionally less work.
3. The padded query rows (`i ≥ lens[b]`) are still computed: they attend to the valid keys like any other row.

### Implementation
```include cuda/solution.cu
```

### Complexity
- FLOPs: `4·B·H·S·lens·d` (summed over the batch), no scratch memory, no `S × S` matrix.
- The grid is `⌈S/32⌉ × B·H` blocks of 256 threads; shared memory is 17 KB per block at `d = 64`.

## Performance on your GPU
```perf-table
```
Both benchmarks run at about 3.0 TFLOP/s with the fused kernel: 11.4 ms for `(B, H, S, d) = (2, 16, 2048, 64)` and 1.44 ms for 256 short heads `(16, 16, 256, 64)`. The three-kernel version takes 46.9 ms and 5.7 ms (4.1× and 4.0× slower; 0.73 TFLOP/s) and needs 537 MB / 67 MB of scratch. The fused kernel is not near the 44 TFLOP/s FP32 peak: each thread computes two scores per tile so every FMA costs about one shared-memory read. [Flash attention](#/arena/flash-attention) shows what register tiling does for `d = 64` (16 TFLOP/s). The ragged-length test (`lens = 1000 / 513 / 64 / 1`) is a correctness test only; blocks of the short sequences finish early and the long sequence determines the runtime.

## Common mistakes
- **`lens` indexed by the pair instead of the batch** (`lens[bh]`, `lens[bh % H]`): a *Wrong Answer* with garbage or `nan` as soon as `H > 1` (the very first example has two heads).
- **Ignoring `lens`** (using `S` keys): *Wrong Answer* as soon as a sequence is padded (Example 2).
- **Using only batch 0's length** (`lens[0]`): Example 2 catches it (expected 5, got 4.5).
- **Wrong slab offset** (`bh % H`, or the key slab of head 0 for every head): *Wrong Answer* from Example 1 on.
- **Off-by-one in the mask** (`j ≤ N` includes one padding key, `j < N − 1` drops the last real one): *Wrong Answer* (the padding rows of `K` are random in the tests, so the leak is visible).
- **No max subtraction**, **no `1/√d`**, **Q and K swapped**: *Wrong Answer*; the "huge scores" test overflows `exp` without the maximum.
- Remember that `output` is uninitialized and padded *queries* must be written too; the harness fills the output with a recognizable pattern so a skipped row is a *Wrong Answer*.

## Going further
Production kernels batch the ragged sequences differently: "varlen" FlashAttention concatenates the sequences without padding and passes cumulative offsets, so no work is spent on padding at all. Fusing the head split with the output projection, caching `K`/`V` between decoding steps, and sharing `K`/`V` heads between query heads are the subject of [grouped-query attention](#/arena/grouped-query-attention).
