## Overview
Softmax attention is expensive because `exp(q · k)` does not factor: every query has to be compared with every key. Replace it by a product of **feature maps**, `φ(q) · φ(k)` with `φ(x) = elu(x) + 1` (always positive), and the sum over keys can be **re-associated**:

`Σ_{j ≤ i} (φ(q_i) · φ(k_j)) v_j = φ(q_i)ᵀ · ( Σ_{j ≤ i} φ(k_j) v_jᵀ ) = φ(q_i)ᵀ · S_i`

`S_i` is a `d × d` matrix that only depends on the prefix, plus a vector `z_i = Σ_{j ≤ i} φ(k_j)` for the denominator. Computing it for all `i` costs `O(S d²)` instead of `O(S² d)` and needs no `S × S` matrix, which is why the largest tests use `S = 32,768`. The catch is that the causal version is a **running sum over tokens**, and a naive loop over tokens is sequential: with 8 heads that uses 8 of the GPU's 66 SMs. This problem is therefore about turning a recurrence into a parallel algorithm: the *chunkwise* form.

Two small details decide correctness: the feature map is applied to `Q` and `K` but **not** to `V`, and the denominator includes `ε = 10⁻⁶`. With inputs around −30, `φ ≈ 10⁻¹³`, the products are `10⁻²⁶` and `ε` is the whole denominator: a test uses exactly that, and an implementation without `ε` returns values of order 1 instead of order `10⁻²⁰`. It builds on the tiled products of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the chunked scans of [Puzzle 13](#/puzzles/p13_prefix_sum_blocks); [linear recurrence](#/arena/linear-recurrence) is the one-dimensional cousin of the state update.

## Approach 1: The recurrent form, one block per head
### Intuition
Run the recurrence literally. One block of `d` threads per head; thread `b` keeps the column `b` of the state, `S[a][b]` for all `a`, in registers, plus a copy of `z`. For every token: compute `φ(q)`, `φ(k)` (shared memory, two barriers), update `S[a][b] += φ(k_a) v_b` and `z_a += φ(k_a)`, and produce `out_b = Σ_a φ(q_a) S[a][b] / (Σ_a φ(q_a) z_a + ε)`. No cross-thread reduction is needed, which makes this a good sequential implementation. It is also how linear-attention models are *run* at inference time.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `O(S d²)` per head, memory `O(d²)` per head: asymptotically optimal.
- Parallelism: only `H` blocks of 64 threads, and `S` strictly sequential steps. At `S = 32,768` one step takes about 0.9 µs (two barriers and about 250 FMAs per thread), 30 ms in total, while 58 of 66 SMs sit idle.
- The *quadratic* alternative (compute the masked `φ(Q) φ(K)ᵀ`, then multiply by `V`) is `O(S² d)` and needs a `S × S` matrix per head, which is 4 GB at `S = 32,768`; it is not a way out for the long tests.

## Approach 2: Chunkwise-parallel form
### Intuition
Cut every head's sequence into chunks of `C = 64` tokens. The recurrence is a sum, so the state *before* chunk `c` is the sum of the per-chunk contributions of chunks `0..c−1`. Three steps:

1. **`chunk_state`** (grid = chunks × heads, fully parallel): the contribution of chunk `c` alone, `ΔS_c = Σ_{j ∈ c} φ(k_j) v_jᵀ` (a `d × d` matrix) and `Δz_c`. Each thread owns a 4 × 4 patch of `ΔS_c` and does 16 FMAs per pair of 128-bit shared-memory loads.
2. **`prefix`**: an exclusive scan of the `ΔS_c` and `Δz_c` over the chunks, one thread per matrix element (`d² + d` of them per head). Each thread walks the 512 chunks in order but issues 8 loads at a time; with plain one-load-at-a-time it took 0.82 ms instead of 0.33 ms.
3. **`chunk_out`** (parallel again): for the 64 queries of a chunk, `out = [φ(Q) S_before + (tril(φ(Q) φ(K)ᵀ)) V] / [φ(Q) z_before + tril(φ(Q) φ(K)ᵀ) 1 + ε]`. The first term is the contribution of everything before the chunk (a 64 × d times d × d product), the second is the chunk's own causal interaction (a 64 × 64 lower-triangular matrix, computed with the same 4 × 4 patches, stored transposed in shared memory and multiplied with `V`). The denominator pieces come from the same registers: the row sums of the masked 64 × 64 matrix plus a strided dot product with `z_before`, reduced over the 16 lanes of a row by shuffles.

Tokens past `S` in the last, partial chunk are loaded as zeros; they can only influence rows beyond `S`, which are never stored. The causal mask inside the chunk is `j ≤ i` (the diagonal is included).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `O(S d² + S C d)` per head: the `d²` term is the state, the `C` term the intra-chunk "attention". For `d = 64` both are about equal.
- Memory: the per-chunk states, `H · ⌈S/64⌉ · (d² + d)` floats (68 MB for the 32,768-token benchmark), written once by `chunk_state`, rewritten in place by `prefix`, read once by `chunk_out`.
- Depth: three kernel launches; the only sequential part is the scan over `S/64` chunks.

## Performance on your GPU
```perf-table
```
`(H, S, d) = (8, 32768, 64)`: **2.10 ms** for the chunkwise kernels against 30.1 ms for the recurrence (14× faster). `(H, S, d) = (64, 2048, 32)` (many short heads, so even the recurrence has 64 blocks to run): 0.51 ms against 1.89 ms (3.7×). In the long case the profile is `chunk_out` 1.34 ms, `chunk_state` 0.38 ms, `prefix` 0.33 ms. The kernel moves 268 MB of inputs and outputs in 2.1 ms, i.e. about 130 GB/s, far from the 672 GB/s DRAM limit: `chunk_out` needs 68 KB of shared memory per block, so only one block fits an SM, and with 8 warps per SM its load phase (global read, `exp`, transposed shared stores) is not hidden by arithmetic. Halving the shared-memory footprint (a 32-token chunk, or streaming the state in halves) to fit two blocks per SM is the obvious next step and was not tried.

## Common mistakes
- **Wrong feature map**: `max(x, 0) + 1` or plain `exp(x)` instead of `elu(x) + 1` give small but clear differences (*Wrong Answer*, already on the examples). The tests use inputs around zero, mostly negative and mostly positive values so that both branches matter.
- **Applying `φ` to `V`** (*Wrong Answer*). **Dropping the `ε`** (*Wrong Answer* on the "every input is −30" test only: for ordinary data the denominator is large and `ε` is invisible). **Forgetting the `z` terms in the denominator** (the recurrence without `z_a += φ(k_a)`): wildly wrong outputs, *Wrong Answer* on Example 1.
- **Excluding the diagonal** (`j < i`) or **forgetting the mask inside the chunk** (the future tokens of the chunk leak in): *Wrong Answer* on Example 1.
- **Using the state after the chunk instead of before it** (an inclusive scan): the chunk's own tokens are counted twice (*Wrong Answer*). **Reading the wrong chunk's state**: *Wrong Answer* from the second chunk on, which is why there is a test with `S = 65`.
- **An `O(S²)` approach with an `S × S` buffer**: correct on small tests, impossible at `S = 32,768` (a 4 GB buffer per head); the benchmark sizes force `O(S d²)`.

## Going further
Katharopoulos et al. (2020) introduced this feature map and the RNN view; the chunkwise-parallel algorithm is the one used by GLA, RetNet and Mamba-2 ("state space duality") and by the `flash-linear-attention` kernels: the same two-level structure, with a matrix state, decay factors and tensor-core matmuls inside the chunk. [Linear recurrence](#/arena/linear-recurrence) is the scalar version of the scan in step 2, and the selective-scan problem later in the bank generalizes it to the Mamba state.
