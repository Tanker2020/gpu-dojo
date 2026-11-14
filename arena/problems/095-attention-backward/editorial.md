## Overview
[Softmax attention](#/arena/softmax-attention) computes `O = softmax(scale · Q Kᵀ) V`. The backward pass is the chain rule applied to those three steps, in reverse, with `P = softmax(S)` the `M × N` probability matrix and `dO` the incoming gradient:

- the last step `O = P V` gives `dV = Pᵀ dO` and `dP = dO Vᵀ`;
- the softmax gives, for every row, `dS = P ∘ (dP − D)` where `D = Σⱼ P·dP` is **one number per row**. This is the row-wise Jacobian-vector product of the softmax; leaving out the `− D` (treating the softmax as an elementwise function) is the classic mistake;
- the first step `S = scale · Q Kᵀ` gives `dQ = scale · dS K` and `dK = scale · dSᵀ Q`.

That is five matrix products (`S`, `dV`, `dP`, `dQ`, `dK`) and two row-wise passes. The formulas were checked against central finite differences of the forward pass in double precision during development (largest relative discrepancy 5e-10 on five small shapes, including `d = 1` and a score scale of 3). The note that `O` is not an input matters: `D` equals `dO · O` row by row, but you have to get it from `P` and `dP` (or by rerunning the forward pass), which is why the fast design below makes a pass over the keys before it computes any gradient.

The design question is the same as in [FlashAttention](#/arena/flash-attention): `P` has `M · N` elements. At `M = N = 4,096` that is 64 MB per matrix, and the straightforward solution holds two of them (`P` and `dS`) and reads and writes them several times. The fast solution never stores an `M × N` matrix: it recomputes `P` and `dS` tile by tile from `Q`, `K`, `V` and two numbers per query row.

## Approach 1: materialize `P` and `dS`, one thread per output element
### Intuition
Do exactly what the formulas say, one kernel per step: scores into a scratch matrix, a block-per-row softmax in place, `dV`, `dP`, the `dS` row pass, `dQ` and `dK`. Every product is a plain dot-product loop with one thread per output element and no tiling.

### Implementation
```include cuda/naive.cu
```

### Complexity
Work: five products of `M · N · d` (or `dv`) multiply-adds, plus `O(M · N)` for the softmax and `dS` rows. Memory: two `M × N` scratch matrices (`2 · 64 MB` at 4,096²; 512 MB at the largest `M = N = 8,192`), written and read several times. The products have no data reuse: every thread reloads its operands from the cache, so they run at under 1 TFLOP/s here (866 GFLOP/s at 4,096²).

## Approach 2: the same plan with a real SGEMM
### Intuition
Replace the five hand-rolled products by one register-blocked SGEMM (128 × 128 tiles, an 8 × 8 patch per thread) that takes arbitrary strides, so that `Pᵀ`, `Kᵀ` and `dSᵀ` are read in place and no transposes are materialized. The products become fast. The two `M × N` matrices are still written to and read from DRAM.

### Implementation
```include cuda/alt_sgemm_materialized.cu
```

### Complexity
The same FLOPs and the same traffic as Approach 1, but the products reach a few TFLOP/s. This version is a simple one: its loader for transposed operands is not tuned, so the figure below is a lower bound for "unfused with good GEMMs", not the best possible. It is also bound by what is left: at 4,096² the scratch traffic is about 64 MB for each write of `P` and `dS` plus the reads by the next kernels, several hundred MB per call, a quarter or more of the total time.

## Approach 3: recompute `P` per tile, one kernel per output side (the solution)
### Intuition
`P[i][j] = exp(scale · qᵢ·kⱼ − Lᵢ)`, where `Lᵢ = log Σⱼ exp(scale · qᵢ·kⱼ)` is the row's log-sum-exp. So `P` for a 64 × 64 tile can be rebuilt from the `Q` and `K` tiles and 64 numbers `Lᵢ`. Likewise `dS` needs only `dP` (a 64 × 64 tile of `dO Vᵀ`) and the 64 numbers `Dᵢ`. Nothing of size `M × N` is ever stored.

The kernels:
1. **Query kernel** (one block per 64 queries). Pass A walks over all key tiles and keeps, for each row, a running maximum `m`, a running sum `l = Σ exp(s − m)` and a running `Σ exp(s − m) · dP`; whenever the maximum grows, `l` and the third sum are multiplied by `exp(old max − new max)` (the *online softmax*: the same recurrence as in [Flash Attention](#/arena/flash-attention)). At the end `Lᵢ = m + log l` and `Dᵢ = (Σ exp(s − m)·dP) / l`; both are written to global memory. Pass B walks over the key tiles again, rebuilds `P` and `dS` in registers and accumulates `dQ`.
2. **Key kernel** (one block per 64 keys). Walks over all query tiles, rebuilds `P` and `dS` from `Lᵢ` and `Dᵢ` and accumulates `dV` and `dK`.

Because each output row (`dQ[i]`, `dK[j]`, `dV[j]`) belongs to exactly one block, there are no atomics and the result is deterministic. (FlashAttention 2 uses one kernel and `atomicAdd` for `dQ`; here the extra recompute of `P` and `dP` for `dQ` is the price of avoiding them.)

### Implementation
```include cuda/solution.cu
```

### Complexity
Each tile pair does 2 products in pass A, 3 in pass B (`S`, `dP`, `dQ`) and 4 in the key kernel (`S`, `dP`, `dV`, `dK`): 9 products of `64 × 64 × d` instead of the minimal 5, but with only `O((M + N) · d)` bytes of traffic. The tiles are 64 × 64 with 256 threads and a 4 × 4 patch per thread: one 128-bit shared-memory read per operand for 16 multiply-adds. Products that sum over the tile's rows (`dV`, `dK`, `dQ`) are done in the "dot along the contiguous axis" form: both operands are read as `float4` along their contiguous axis, with rows padded to 68 floats so that a quarter-warp's rows fall into different banks (with 64-float rows the same access would hit a few banks repeatedly; this is an estimate from the layout, not a profiler result). Dynamic shared memory is about 82 KB per block, so one block per SM is resident, which is why small `M` leaves some of the 66 SMs idle (`M = 4,096` is only 64 blocks).

## Performance on your GPU
```perf-table
```
Measured on the RTX 4070 Ti SUPER: 1.78 ms at (4,096, 4,096, 64, 64), 2.27 ms at (2,048, 8,192, 64, 32) and 1.56 ms at (8,192, 1,024, 32, 64). Counting only the five necessary products as "useful" work that is 6.0, 3.8 and 2.4 TFLOP/s; the kernels really execute nine products. Approach 1 needs 12.4, 9.9 and 4.7 ms (3 to 7 times slower, "slow" to "very slow"), and the SGEMM-based Approach 2 5.1, 5.1 and 3.7 ms (2.4 to 3.0 times slower). No profiler run was made, so the split between "the materialized matrices cost DRAM time" and "my transposed loaders are not tuned" in Approach 2 is an inference. The fused kernels are not close to the FP32 peak: the one-block-per-SM occupancy and the 9-versus-5 products are the first things a faster version would attack.

## Common mistakes
- **Forgetting the `− D` term** (`dS = P ∘ dP`): Wrong Answer on Example 1, every time. The softmax is not elementwise.
- **Forgetting `scale` in `dQ` or `dK`** (or `1/sqrt(d)` entirely): Wrong Answer on Example 1; Example 2 has `d = 1`, where the scale is 1, so only the other tests catch it.
- **No row-maximum subtraction**: Wrong Answer on Example 2 (scores 100 and 102; `exp(102)` overflows a float, giving `inf/inf = NaN`).
- **Online-softmax rescale applied to `l` but not to the third sum (or the other way round)**: wrong only when the maximum changes between tiles, i.e. when there is more than one tile of keys; Wrong Answer on the 37 × 91 test (5 of 18 pass).
- **Using base 2 for the exponent without multiplying the scale by log₂ e** (or the log-sum-exp without the `log`): Wrong Answer on Example 1.
- **`dV` built from `dS` instead of `P`**, `dK` from `P` instead of `dS`, or a mixed-up width (`d` where `dv` belongs, `Vt` loaded with `d` columns): Wrong Answer on Example 1. `d`, `dv`, `M` and `N` are different from each other in most tests, so these show up.
- **Not guarding the store of a partial tile** (writing `dQ` rows past `M`): the stray rows land in whatever is allocated next; Wrong Answer here.
- **Missing `__syncthreads()`** between writing a shared tile (`dS`, `P`) and reading it: Wrong Answer in every run here (4 to 6 of 18 tests pass), but a race's verdict is timing-dependent and `racecheck` would also flag it.
- **Not a bug, although it looks like one**: in the fused kernels, leaving out the mask for keys past `N` in pass B, or for queries past `M` in the key kernel, is Accepted here. Padding tiles are loaded as zeros, so the padded keys have `K = 0` and `V = 0` and contribute exactly 0 to `dQ`, and padded queries have `Q = dO = 0` and contribute 0 to `dV` and `dK`. The mask in pass A *is* needed (padded keys would otherwise join the softmax with score 0).

## Going further
- **One kernel with atomics**: FlashAttention 2 walks key blocks in the outer loop and accumulates `dQ` with `atomicAdd` in global memory, which needs 7 products instead of 9. On this card with `d = 64` the atomics are cheap compared with the products; trying it is a good exercise.
- **Tensor cores**: the products are 64 × 64 × 64 tiles, a natural fit for `mma.sync` ([Tensor-Core GEMM](#/arena/tensor-core-gemm)). Real implementations (FlashAttention, Triton's tutorials, cuDNN's fused attention) run in half precision with float accumulation and reach several times the throughput here.
- **Causal masks and multiple heads** change only the loop bounds and the grid: see [Causal Attention](#/arena/causal-attention) and [Multi-Head Attention](#/arena/multi-head-attention). The same backward pattern (recompute instead of store) is used for [LayerNorm Backward](#/arena/layernorm-backward) and in the capstone [Transformer Block](#/arena/transformer-block).
- **Memory**: the point of the exercise: forward + backward of attention in `O(N)` memory is what makes long-context training possible.
