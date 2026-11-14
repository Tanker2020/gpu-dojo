## Overview
The last layer of a language model multiplies the final activations `X` (`N` tokens x `D` features) by the vocabulary matrix `W` (`C` classes x `D`) to get **logits** `Z = X·Wᵀ` (`N x C`), and the training loss is the mean softmax cross-entropy of those logits against the correct class. A straight implementation computes `Z`, stores it, and then runs [Cross-Entropy](#/arena/cross-entropy) on it. With a 131,072-word vocabulary and 32,768 tokens `Z` is 4.3 billion floats, **17 GB**, more than this card has (16 GB); real training runs hit the same wall earlier because the gradient is as large again.

The key observation: the loss needs, per row, only three numbers, the maximum logit `m`, the sum of exponentials `s = Σ exp(z - m)` and the logit of the label. All three can be accumulated while the logits stream by, so each tile of `Z` is used and forgotten the moment it is computed. This is the **online softmax** that also drives [FlashAttention](#/arena/flash-attention): keep a running `(m, s)` and, when a new tile has a larger maximum `m'`, rescale the old sum by `exp(m - m')` before adding the tile's terms. The same merge combines two partial results, which is what lets the work be split over several blocks. Subtracting the maximum is not optional: the logits in the tests reach several hundred, and `exp(89)` is already infinity in float (Example 2 has a logit of 100).

The matrix multiplication is `2·N·C·D` flops; the logits are `N·C` values. The ratio decides how much fusion helps: with small `D` the product is cheap and writing and re-reading the logits (8 bytes per logit) dominates, with large `D` it is compute-bound either way. The measurements below show both.

## Approach 1: materialize the logits (chunked) with a simple tiled GEMM
### Intuition
Three kernels per chunk of rows: a 16 x 16 shared-memory tiled GEMM writes the chunk's logits to global memory; one block per row computes the stable log-sum-exp minus the label logit; a final kernel averages. The chunk is limited to 64 MB of logits so the test with a 17 GB logits matrix still fits: a version that allocates all `N x C` floats gets a failed `cudaMalloc` there.

### Implementation
```include cuda/naive.cu
```

### Complexity
`2NCD` flops in a GEMM that reaches only 2.6 to 3.0 TFLOP/s (a 16 x 16 tile has the same two-shared-loads-per-FMA problem as in [GEMM](#/arena/gemm)), plus `8NC` bytes of logits traffic: 26.3 ms and 22.4 ms for the two benchmarks, 4.4 to 6.7 times slower than the fused kernel.

## Approach 2: materialize the logits, but with the fast GEMM
### Intuition
The same three-stage pipeline with the fused kernel's register-blocked SGEMM (128 x 128 tiles, 8 x 8 outputs per thread) writing the logits, so the only difference to the best solution is that every logit makes a round trip through global memory. This isolates what *fusion itself* buys, separately from having a good GEMM.

### Implementation
```include cuda/alt_materialize_sgemm.cu
```

### Complexity
For `N = 8,192, D = 128, C = 32,768` the logits are 1 GiB; writing and re-reading them is 2.1 GB, about 3.2 ms at the DRAM bandwidth of this card (672 GB/s), on top of the 3.9 ms GEMM: 8.9 ms against 3.9 ms for the fused kernel (2.3x). For `N = 2,048, D = 1,024, C = 16,384` the logits are only 128 MB and the GEMM is 16 times as long per logit: 5.3 ms against 5.05 ms (1.05x). **When the GEMM is compute-bound, fusion is mainly a memory saving, not a time saving**; the time saving appears when `D` is small relative to the number of classes (here `D = 128`).

## Approach 3: fused
### Intuition
A block owns 128 rows of `X` and a range of 128-class tiles of `W`. For each class tile it runs the SGEMM main loop (`W`'s rows are contiguous along `d`, so they play the role of `Bᵀ`; both tiles are staged transposed in shared memory with a padded leading dimension so that the stores are conflict-free), then folds the 128 x 128 tile into the running statistics held in registers: for each of its 8 rows a thread updates `(m, s)` over its 8 columns and picks up the label logit if its column equals the label. Columns beyond `C` count as `-infinity`. After the last tile, the 16 threads that share a row merge their `(m, s)` pairs with shuffles (the log-sum-exp merge) and write one `(m, s, target)` triple per row. If `N` is small there are too few row blocks to fill the GPU (8,192 rows is 64 blocks for 66 SMs), so the class range is **split over several blocks** (about three waves in total), each writing a triple, and a second kernel merges the triples per row, forms `m + log(s) - target`, and adds the row losses divided by `N` into `loss` with one `atomicAdd` per block (so `loss` is cleared first, and the last bits depend on the order of the atomic adds, which is within the tolerance).

### Implementation
```include cuda/solution.cu
```

### Complexity
`2NCD` flops, `N·C` exponentials (a small cost unless `D` is tiny), and no logits traffic: the only memory traffic is `X`, `W` and the scratch triples (12 bytes per row per split). 3.9 ms and 5.05 ms for the benchmarks = 17.5 and 13.5 TFLOP/s of FP32, which is the register-blocked SGEMM speed of the [GEMM](#/arena/gemm) problem (21.7 TFLOP/s there for a square matrix) minus the cost of the exponentials and the small `D` (a 128 x 128 tile with `D = 128` has 16 k steps per tile to amortize its epilogue). The 17 GB test needs only 0.4 MB of scratch (an estimated 30 ms at the benchmark's FLOP rate; it is not timed separately).

## Performance on your GPU
```perf-table
```
The "GB/s" column is the traffic of the inputs `X` and `W` only. For all three approaches the useful measure is GFLOP/s of the GEMM (`2·N·C·D`): the fused solution is at 13 to 17.5 TFLOP/s, the best materializing version at 7.7 to 12.8, the simple tiled one at 2.6 to 3.0.

## Common mistakes
- **No maximum subtraction**: `exp` overflows to infinity, the loss becomes `inf` or NaN: Wrong Answer on Example 2 (1 of 21 tests pass) for both the naive and the fused version.
- **Not rescaling the running sum when the maximum grows** (`s += tile_sum` with the new `m`): wrong only when the maximum changes between class tiles, so the small tests pass; it fails at the first test with many class tiles (14 of 21 pass). The merge of the splits' partial results has the same trap (4 of 21 pass without the rescale: the first test where the splits are used).
- **Label handling**: forgetting the label logit (Wrong Answer on Example 1), treating label 0 as "no label" (e.g. `lab > 0 &&` in a guard), or dropping the last class from the sum or counting the padding columns `c >= C` of the last partial tile as zero logits (`exp(0 - m)` is added for the padded columns): each fails on Example 1 or on the tests with the first/last class and `C` that is not a multiple of the tile.
- **Wrong mean**: dividing by `N - 1` or adding the loss into an uncleared `loss` (`cudaMemset` forgotten before the `atomicAdd`; the harness fills `loss` with a pattern): Wrong Answer on Example 1.
- **Vector loads with `D % 4 != 0`**: a misaligned `float4` read, Runtime Error on the first such test (3 of 21 pass). **Reading past `D` in the scalar path**: the extra elements are multiplied with zero-padded partners so the loss is right (21 of 21 tests pass) but the verdict is **Memory Error**.
- **Allocating the whole logits matrix** (here by setting the chunk to all `N` rows in the first approach): 20 of 21 tests pass and the 17 GB test fails with a Runtime Error because the allocation fails. The memory rule is physical here, not counted by the judge.
- Changing only how many class splits the kernel uses is **not a bug**: it stays Accepted (just on a different performance curve).

## Going further
- This is the **chunked/fused cross-entropy** of Liger-Kernel and of the "cut cross-entropy" line of work: the same fusion also does the backward pass, since `dZ = softmax(Z) - onehot` can be computed tile by tile from the saved per-row `(m, s)` and immediately multiplied into `dX = dZ·W` and `dW = dZᵀ·X`, again without ever storing `Z`.
- With half-precision inputs the matrix multiplication moves to the tensor cores ([Tensor-Core GEMM](#/arena/tensor-core-gemm)), while the exponentials stay in float; then the `exp` throughput of the special-function units becomes a visible part of the profile.
- Techniques: label smoothing and `ignore_index` need a few more terms per row; z-loss (`log(s)²`) is a free by-product of the statistics you already have; the split-then-merge structure is also how FlashDecoding handles long sequences ([Paged-Attention Decode](#/arena/paged-attention-decode)).
