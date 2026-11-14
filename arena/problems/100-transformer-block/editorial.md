## Overview
A pre-norm decoder block is the unit that GPT-style models repeat dozens of times. Every stage is a problem from earlier in this bank, so this is mostly an exercise in assembling them and noticing where the time goes:

| stage | operation | earlier problem |
|---|---|---|
| 1, 5 | row LayerNorm (two-pass variance, `eps = 1e-5`) | [LayerNorm](#/arena/layer-norm), [LayerNorm Backward](#/arena/layernorm-backward) |
| 2, 4, 6 | projections `h · W` with `W` stored (input, output) | [GEMM](#/arena/gemm), [Linear + ReLU](#/arena/linear-relu) |
| 3 | causal multi-head attention, `1/sqrt(dh)`, online softmax | [Causal Attention](#/arena/causal-attention), [Multi-Head Attention](#/arena/multi-head-attention), [Flash Attention](#/arena/flash-attention) |
| 6 | tanh GELU between the two MLP projections | [GELU](#/arena/gelu) |
| 4, 6 | residual adds (`x + attn`, `x2 + mlp`) | any elementwise kernel, here fused into the GEMM epilogue |

The cost splits unevenly. For `S = 2,048, D = 512, F = 2,048` the matrix products are about 13 GFLOP (Q/K/V and output projections 4.3, the two MLP products 8.6) and the causal attention about 4.3 GFLOP; the LayerNorms and residuals are `O(S · D)` memory-bound work (a few MB). So there are two things to get right: fast matrix products and **attention that never writes the `H × S × S` score matrices** (134 MB for this shape, written and read three times by a straightforward implementation).

Every stage matters to the output, and the tests are built so that none can be dropped (see "Common mistakes" for the verdicts): a missing residual, a missing LayerNorm, a missing causal mask, a missing `1/sqrt(dh)`, a ReLU or sigmoid instead of the tanh GELU, and even the exact (`erf`) GELU all fail, as does swapping `Wq` and `Wk`, using the weights transposed, a wrong epsilon, or computing the variance as `E[x²] − mean²`.

## Approach 1: the eager op-by-op pipeline (naive)
### Intuition
One simple kernel per operation: a block-per-row LayerNorm, a classic 16 × 16 shared-memory tiled matrix product for all six products, then attention as three kernels (scores for all heads into an `H × S × S` buffer with one thread per element, a masked row softmax with one block per (row, head), and a weighted sum with one thread per output element), a separate GELU kernel and two separate residual-add kernels. This is how a framework executes the block op by op without fusion.

### Implementation
```include cuda/naive.cu
```

### Complexity
The same FLOPs as the fast version, but: the 16 × 16 tile product has far less data reuse per thread than the register-blocked one (its throughput was not measured separately); the attention writes and reads `H · S²` floats several times (for `S = 4,096, H = 4` the score matrices are 268 MB) and its dot products have no data reuse; every intermediate (`h1, q, k, v, a, ao, x2, h2, m`) goes through global memory. 14.8 ms for the first benchmark shape.

## Approach 2: good GEMMs and fused epilogues, but eager attention
### Intuition
Replace the matrix products by one register-blocked SGEMM (128 × 128 tiles, 8 × 8 per thread, the kernel from [GEMM](#/arena/gemm)), with the residual add and the GELU done in its epilogue (no extra kernels or passes over `m` and `x2`) and the three Q/K/V products in one launch. Keep the materialized-score attention.

### Implementation
```include cuda/alt_eager_attention.cu
```

### Complexity
The matrix-product time drops by several times, but the total only goes from 14.8 to 11.6 ms: the materialized attention is now most of the block (about 9 of the 11.6 ms, as the difference to the next approach shows). That is the lesson of this problem: after the GEMMs are good, the unfused attention dominates.

## Approach 3: fused flash-style attention (the solution)
### Intuition
Same GEMM and LayerNorm kernels as Approach 2 (a LayerNorm with one warp per row and the row in registers), plus an attention kernel that follows [Flash Attention](#/arena/flash-attention): one block per (64 queries, head), keys in tiles of 64, scores for the tile in registers (a 4 × 4 patch per thread), the **online softmax** (running maximum, running sum, rescaled output accumulator), and the probabilities passed to the `P · V` product through shared memory. The causal mask is applied inside the tile (`j ≤ i`), key tiles beyond the query tile are never visited, and blocks are launched longest first. Heads are column blocks of `q, k, v` (the kernel reads them with a row stride of `D` and a column offset of `hd · dh`, so no transposes are needed), and the head width may be any `dh ≤ 64`. Seven launches in total: `LN1, QKV, attention, Wo (+x), LN2, W1 (GELU), W2 (+x2)`.

### Implementation
```include cuda/solution.cu
```

### Complexity
No `S × S` array exists; attention reads `q, k, v` once per (query tile, key tile) pair it needs and writes `a`. What remains in memory is the activations (a handful of `S · D` and `S · F` arrays, a few MB to 16 MB each here) and the weights; the products and the attention are the bulk of the time, so the block is limited by arithmetic rather than DRAM.

## Performance on your GPU
```perf-table
```
Measured on the RTX 4070 Ti SUPER: 2.53 ms for (S, D, H, F) = (2,048, 512, 8, 2,048), 2.31 ms for (4,096, 256, 4, 1,024) and 0.96 ms for (1,024, 512, 8, 1,024). Counting the 12.9 GFLOP of products plus `2 S² D` for causal attention as useful work (the benchmark's formula), that is 6.8, 6.5 and 5.6 TFLOP/s; no profiler run was made and no peak was looked up, so no percentage of peak is claimed. The eager pipeline needs 14.8, 22.1 and 4.3 ms (4.5 to 9.7 times slower), the version with good GEMMs and eager attention 11.6, 20.4 and 3.0 ms. At `S = 4,096` the score matrices are 268 MB, which is why the eager attention scales so badly with sequence length: it is quadratic in memory traffic, not only in FLOPs.

## Common mistakes
Every one of these was tried on the solution (or the naive) and judged; all failed on **Example 1 or 2** unless noted.
- **No causal mask**, or looking at the whole key range: Wrong Answer on Example 1.
- **No `1/sqrt(dh)` scale**: Wrong Answer on Example 1 (the logits are 8 times too large for `dh = 64`).
- **A missing residual**: after the attention (`x2 = a·Wo`), after the MLP (`out = m·W2`), or taking the second residual from `x` instead of `x2`: Wrong Answer on Example 1 each time.
- **A missing LayerNorm** (either one) or a wrong LayerNorm: an unbiased variance (`/ (D − 1)`) or `eps = 1e-3` fail on Example 1. A wrong epsilon of `1e-6` instead of `1e-5` passed the first version of the tests, because with unit variance it changes the result by 5e-6 relative; the low-variance test (`std = 0.02`, variance `4e-4`) was added to catch it, and it then fails (11 of 20 pass). Likewise computing the variance as `E[x²] − mean²` passed until the mean-90 test replaced a milder one (10 of 20 pass now).
- **The wrong activation**: ReLU, no activation, and the sigmoid approximation `u · σ(1.702 u)` all fail on Example 1; so does the **exact `erf` GELU**, which differs from the tanh form by up to 5e-4 and is rejected by the `1e-4` tolerance (the statement says which formula to use).
- **Weights**: using the matrices as `(output, input)` instead of `(input, output)` (transposed): Wrong Answer on Example 1; swapping `Wq` and `Wk`: passes Example 1 (two tokens, one head) but fails Example 2 and everything after it.
- **Head layout**: a wrong column offset for the head or one head too few in the grid: Wrong Answer on Example 2, the first test with two heads.
- **No softmax maximum**: fine for moderate scores, Wrong Answer on the test with scores of size 100 to 200 (12 of 20 pass; a milder version of that test, with scores up to about 90, was not enough to overflow `exp2f`, which is why the scores were made larger).
- **A missing guard in the GEMM loader** for the last, partial tile of the weights: correct output, but a Memory Error (all 20 tests pass, then memcheck complains).
- **A missing `__syncthreads()` before the probabilities are stored over the key tile**: the outputs were wrong only on the largest benchmark shape in my run (17 of 20 pass), small tests passed; a typical timing-dependent race.

## Going further
- **Tensor cores**: all six products and both attention products are matrix multiplications; with `mma.sync` or WMMA in half precision ([Tensor-Core GEMM](#/arena/tensor-core-gemm), [Matmul FP16](#/arena/matmul-fp16)) the block runs several times faster, which is what real inference engines do (this is also why their tolerance is much looser than the `1e-4` here).
- **More fusion**: LayerNorm can be fused into the prologue of the following GEMM, residual and LayerNorm together ([Fused Residual RMSNorm](#/arena/fused-residual-rmsnorm)), and the QKV projection with the first attention tile; a decode-step variant only has one query row and is bandwidth-bound on the weights and the KV cache ([Paged Attention Decode](#/arena/paged-attention-decode)).
- **Variants**: grouped-query attention ([Grouped Query Attention](#/arena/grouped-query-attention)), RMSNorm and SwiGLU ([RMS Norm](#/arena/rms-norm), [SwiGLU](#/arena/swiglu)), rotary embeddings ([RoPE](#/arena/rope)) and a sliding window ([Sliding Window Attention](#/arena/sliding-window-attention)) are what modern decoders change in this block.
- **Training**: the backward pass of this block is built from [Attention Backward](#/arena/attention-backward), [LayerNorm Backward](#/arena/layernorm-backward) and transposed GEMMs.
