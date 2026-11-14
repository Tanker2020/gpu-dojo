## Overview
Grouped-query attention (GQA) keeps all `Hq` query heads but shares each key/value head between `g = Hq / Hkv` of them. The motivation is memory traffic when generating text: at every step the model reads the whole **KV cache** (`B × Hkv × Skv × d` floats for K and again for V), and with `g = 4` or `8` that cache is 4 or 8 times smaller. For a kernel writer the problem has three new ingredients compared with [multi-head attention](#/arena/multi-head-attention):

1. **The head mapping.** Query head `h` uses kv head `h / g` (contiguous groups). Interleaved groups (`h % Hkv`) are a different, wrong, model. The tests use shapes with groups of 1, 2, 3 and 4, `Hkv = 1`, and batch > 1.
2. **A causal mask aligned to the end.** The `Sq` queries are the last `Sq` positions: query `i` sees keys `0 .. Skv − Sq + i`. `Sq = Skv` is prefill, `Sq = 1` is one decoding step against a cache. Forgetting the offset `Skv − Sq` is the classic bug.
3. **Reusing the shared K/V.** The `g` query heads of a group are consecutive in `Q`, so for one `(batch, kv head)` their queries form **one contiguous `(g·Sq) × d` matrix**. A kernel that tiles *that* matrix loads every `K`/`V` tile once for all `g` heads. The tempting alternative, copying `K` and `V` `g` times so that a multi-head kernel can be reused (`repeat_kv`), multiplies the traffic by `g`.

It builds on the tiled multiplication of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the stable softmax of [Puzzle 22](#/puzzles/p22_softmax); the online-softmax loop is explained in [softmax attention](#/arena/softmax-attention).

## Approach 1: Expand K and V, then textbook attention per head
### Intuition
Do what a framework's reference implementation does: a copy kernel produces `Ke`, `Ve` with `Hq` heads (`Hq/Hkv` copies of each kv head), then the three-kernel attention runs on `B·Hq` ordinary heads with the aligned causal mask in the softmax. The scores are stored in an `B·Hq × Sq × Skv` scratch tensor.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Extra traffic: `2 · g ·` (K + V size) bytes written and read again by the later kernels (1.07 GB for the decoding benchmark, `4 × 32 × 8192 × 128` floats twice), plus the `B·Hq·Sq·Skv` score tensor (268 MB for the prefill benchmark).
- The score kernel reads `K` with stride `d` (uncoalesced), the softmax uses one thread per row and the weighted sum one thread per output element: for prefill it is 6.8 times slower than the fused kernel.

## Approach 2: Fused attention over the group's query matrix, with split-K for decoding
### Intuition
- **Rows of a group.** A block handles 32 consecutive rows `rr` of the group's `(g·Sq) × d` matrix. Row `rr` is query `rr % Sq` of head `kv·g + rr / Sq`, so the mask limit is `lim = Skv − Sq + rr % Sq`. In a decoding step (`Sq = 1`) the 32 rows are only `g` real rows, but the block still loads each `K`/`V` tile once for all of them.
- **Loop bound.** The block stops at the last key its latest query may see, `Skv − Sq + imax`.
- **Split-K.** For `Sq = 1` the grid would have only `B · Hkv` blocks (32 here) on a GPU with 66 SMs, each streaming 8192 keys in a long serial chain. So when the grid is smaller than 264 blocks the key range is cut into chunks of at least 256 keys, one block per chunk (`blockIdx.z`). Every chunk writes an unnormalized partial result `(m, l, acc)`, and a tiny second kernel merges the partials with the same rescaling as the online softmax: `M = max m_s`, `out = Σ 2^(m_s − M) acc_s / Σ 2^(m_s − M) l_s`. A chunk that lies entirely in the future of a row contributes `m = −∞`, weight 0.
- Prefill has plenty of blocks (2048 here) so the heuristic keeps a single split and the kernel writes the final result directly.

### Implementation
```include cuda/solution.cu
```

### Complexity
- FLOPs: `4·B·Hq·d · Σ_i (Skv − Sq + i + 1)`, i.e. only the visible keys.
- Traffic: each `(b, kv head)` slab of `K` and `V` is read once per block of 32 group rows (not once per query head); scratch memory is only the partials, `nsplit × B·Hq·Sq × (d + 2)` floats.

## Performance on your GPU
```perf-table
```
Prefill `(B, Hq, Hkv, Sq, Skv, d) = (2, 32, 8, 1024, 1024, 64)`: fused 3.07 ms (2.8 TFLOP/s), expand-and-materialize 21.0 ms (6.8× slower). Decode `(4, 32, 8, 1, 8192, 128)`: the whole KV cache is 268 MB, so a kernel at DRAM speed would need 0.4 ms. The split-K kernel takes **1.76 ms (153 GB/s)**; `alt_no_split.cu` (the same kernel without splitting) 4.10 ms, 2.3× slower, because only 32 blocks run; the naive version 5.09 ms (it copies 1.07 GB first, but then its three kernels use all 128 heads as blocks). Even the split kernel is far below the DRAM limit: a 32-row block does the arithmetic for 32 query rows although only 4 of them are real, which wastes most of the work. A decode-specialized kernel would put the *keys* on the parallel axis (a warp per key, a shuffle reduction over `d`) instead; production decode kernels (FlashDecoding, FlashInfer) do exactly that.

## Common mistakes
- **Wrong head mapping**: using kv head 0 for everybody, or `h % Hkv` instead of `h / g`: *Wrong Answer* (the decode example, `Hq = 4, Hkv = 2`, shows it at once).
- **Forgetting the offset of the aligned mask**: with `lim = i` instead of `Skv − Sq + i`, the query sees almost no keys (*Wrong Answer*, already on Example 1). **Off by one** at the diagonal: `lim − 1` drops the token itself, `lim + 1` lets a future key in; both *Wrong Answer*. The "keys grow with position" test makes the second one loud.
- **Key loop bound one short** (`jend = Skv − Sq + imax`): the last key of the block is skipped; for `Sq = Skv = 1` that leaves no key at all and the result is `nan` (*Wrong Answer*).
- **Split-K merging without the rescale** (`w = 1`): every partial counts as if it had the same maximum. It is *Wrong Answer*, but only on the two long-decode tests (`Skv ≥ 512`); the short tests never split, which is why the tests contain them.
- **A split dropping the last tile of its range**, **no max subtraction** (`nan` in the "huge scores" test), **no `1/√d` scale**: *Wrong Answer*.

## Going further
FlashDecoding and FlashInfer implement the split-K merge used here; vLLM's PagedAttention adds a block table so the cache does not have to be contiguous (see the KV-cache manager design problem). Multi-query attention (`Hkv = 1`) and GQA are used by PaLM, Llama 2/3 and Mistral; multi-head *latent* attention (DeepSeek) goes further and compresses the cache itself.
