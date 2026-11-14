## Overview
Causal attention is softmax attention with one extra rule: token `i` may only look at tokens `0..i`. In the `S × S` matrix of scores that is the **lower triangle**; everything above the diagonal is "the future" and must get weight exactly 0. Two things change compared with [plain softmax attention](#/arena/softmax-attention) (which you do not need to have solved first, but the online-softmax loop is the same):

1. **Masking has to happen before the softmax**, by setting the forbidden scores to `-inf`. Writing `0` is wrong: `exp(0 - max)` is a positive weight.
2. **The triangle is a gift for performance**: half of the score matrix never has to be computed. A kernel that simply masks a full square does twice the work it needs. The block that owns query rows `q0..q0+31` can stop its key loop at `q0+31`; only the tile that straddles the diagonal needs the per-element comparison.

It builds on the tiled multiplication of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the stable softmax of [Puzzle 22](#/puzzles/p22_softmax).

## Approach 1: Three kernels, mask inside the softmax
### Intuition
Write attention the way the formula reads: a kernel for `S = Q Kᵀ / √d` (all `S × S` entries), a kernel that softmaxes each row *over the first `i+1` entries only* and zeroes the rest, and a kernel for `O = P V`. The mask is one extra `if`, so this is the first thing most people write.

### Implementation
```include cuda/naive.cu
```

### Complexity
- FLOPs: the two products cost `4 S² d` as written, but half of that multiplies zeros: the useful work is `2 S² d`.
- Memory: an `S × S` float scratch matrix (268 MB at `S = 8192`) that is written by the first kernel, rewritten by the second and read by the third. Profiling at `S = 8192, d = 64` gives 13.6 ms for the score kernel (its threads read `K` rows with stride `d`, so loads are not coalesced), 5.0 ms for the softmax (one thread per row) and 3.2 ms for the weighted sum.

## Approach 2: Fused causal kernel with online softmax and triangular loop bounds
### Intuition
Keep the scores on chip. Each query row carries a running maximum `m`, a running sum `l = Σ exp(s − m)` and the output accumulator; when a tile of keys raises the maximum from `m_old` to `m_new`, the old accumulator and `l` are multiplied by `exp(m_old − m_new)` (this is the *online softmax*; [softmax attention](#/arena/softmax-attention) explains it step by step). What is new here is the loop bound and the mask:

- A block owns 32 query rows and loops over key tiles `0 .. q0+31`, not over all `S` keys. Later keys are in the future of every row of the block.
- Inside that range, the only tiles that contain forbidden entries are the last two (the ones that straddle the diagonal). A score is kept if `j ≤ i` and replaced by `-inf` otherwise. `j = i` is kept: a token attends to itself.
- Keys are visited from 0 upward, so key 0 (always visible) is in the first tile and every valid row has a finite maximum from the very first tile on. That is what makes `exp2(m_old − m_new)` safe (see the dead-row guard for the problem where it is not true: [sliding-window attention](#/arena/sliding-window-attention)).
- Blocks at the bottom of the matrix have the most keys. The grid is launched in reverse so those start first.

### Implementation
```include cuda/solution.cu
```

### Complexity
- FLOPs: `2 S² d` useful, no wasted multiplications except the part of the diagonal tiles above the diagonal.
- Memory: only the inputs and the output plus `K`/`V` re-reads (each block streams its prefix of `K` and `V` from the L2 cache). No scratch.

## Performance on your GPU
```perf-table
```
The fused kernel takes 4.7 ms for `S = 8192, d = 64` (8.6 GFLOP useful, 1.8 TFLOP/s) and 2.2 ms for `S = 4097, d = 128`; the three-kernel version takes 21.4 ms and 10.0 ms, 4.5 times slower, and needs the 268 MB matrix. Run times of the fused kernel for `d = 64`: S = 1024: 0.25 ms, 2048: 0.49 ms, 4096: 1.12 ms, 8192: 4.73 ms, 16384: 11.35 ms. Doubling `S` should quadruple the work; it does only from 4096 to 8192, which tells you that this kernel is *not* limited by arithmetic at the smaller sizes: with a few hundred blocks, the GPU is only partly filled and the longest blocks (hundreds of dependent tile iterations) set the finish time. The same kernel without the triangle (the 8192 × 8192 non-causal version of the softmax-attention problem) takes 6.1 ms, so skipping half of the work bought a factor 1.3, not 2. FP32 peak on this card is about 44 TFLOP/s; the [flash-attention](#/arena/flash-attention) problem shows how far register tiling gets for `d = 64` (16 TFLOP/s).

## Common mistakes
- **Excluding the diagonal** (`j < i`): row 0 then has *no* visible key, its sum is 0 and the output is `nan` (*Wrong Answer*, already on Example 1).
- **Including one future key** (`j ≤ i + 1`): the result is a bit off everywhere (*Wrong Answer*, Example 1: expected 1, got 1.66). The test where keys grow with position makes this loud: a visible future key would carry most of the weight.
- **No max subtraction**: scores around ±100 overflow `exp` and give `nan` (*Wrong Answer*, the "huge scores" test).
- **Forgetting the `1/√d` scale**, **not rescaling the accumulator when the maximum grows**, or **stopping the key loop one tile early**: all *Wrong Answer*. The rescale bug only shows when the maximum changes between tiles, so it needs `S > 16` (it first fails at `S = 33`).
- **Swapping Q and K** (using `K[i]·Q[j]`): Example 1 has `Q = K` and passes; the random tests catch it (*Wrong Answer*).
- **A missing barrier before the shared tile is reloaded**: the small tests happened to pass; the `S = 8192` test fails (*Wrong Answer*), and racecheck would flag it. A race that passes small tests is exactly why the sanitizer runs.
- **Masking after the softmax** (computing a full softmax and zeroing the upper triangle): the rows no longer sum to 1 (*Wrong Answer*). **Softmax over the wrong axis** (normalizing columns instead of rows) is *Wrong Answer* too.

## Going further
Real decoder implementations (FlashAttention-2/3, cuDNN, xFormers) use exactly this triangular loop bound and the reversed block order; they also split very long rows over several blocks and merge the partial `(m, l, acc)` triples at the end ("split-K", which the [grouped-query attention](#/arena/grouped-query-attention) problem needs for decoding). When the mask is a band instead of a triangle you get [sliding-window attention](#/arena/sliding-window-attention); when the sequence has to be processed without any `S × S` memory at all, see [flash attention](#/arena/flash-attention).
