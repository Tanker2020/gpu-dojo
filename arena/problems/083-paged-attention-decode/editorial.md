## Overview
Decoding generates one token at a time, so attention has a single query per sequence and head, and a long list of cached keys and values. There is almost no arithmetic per byte: each cached key is used for one dot product (`2d` flops for `4d` bytes) and each value for one multiply-add. The kernel is **memory-bound**, and its speed limit is how fast the K and V cache can be streamed from DRAM, 672 GB/s on this GPU.

The twist is the *paged* layout. Instead of one contiguous array per sequence, the cache is a pool of pages of `page_size` tokens, and a **block table** maps a sequence's logical page `p` to a physical page. Token `t` is at physical page `block_table[b][t / page_size]`, slot `t % page_size`. Pages of one sequence can be anywhere and in any order, which is what lets a server grow, share (common prompt prefixes) and recycle them. For the kernel it costs one extra load per token to find the page; reading the page itself is as coalesced as before, because the `d` floats of one head at one slot are contiguous.

The arithmetic is the [online softmax](#/puzzles/p22_softmax) with the running max `m`, the running denominator `l` and an accumulator that is rescaled by `exp(m_old - m_new)` whenever the max grows, so that K and V are read exactly once and no array of scores is stored. It is the decode specialization of the attention kernels in [Problem 80](#/arena/grouped-query-attention): with a single query the work is a reduction over the sequence, and the problem is to find enough parallelism for it.

## Approach 1: gather into a contiguous tensor, then dense attention
### Intuition
The path of least thought: copy the pages of every sequence into dense `[B][max_len][H][d]` K and V tensors, then run ordinary attention in three kernels (scores, softmax, weighted sum). Every step is easy; the cost is in the bytes.

### Implementation
```include cuda/naive.cu
```

### Complexity
The gather reads and writes every cached byte once more (the dense K and V are written then read again), the scores go through global memory, and the three kernels use one thread per output row for the weighted sum (only `d` threads per head). Total traffic is about 3x the minimum, and the scratch allocation (`cudaMalloc` of 2 x 268 MB in the 16 x 8 x 128 benchmark) is part of the time. Measured 5.1 ms and 5.5 ms on the two benchmarks, 10.6x slower than the best version. The kernels are also poorly parallel: the score kernel has one thread per token reading its own `d`-float row (strided, uncoalesced across threads), and the weighted sum has `B*H` blocks of `d` threads running a serial loop over thousands of tokens.

## Approach 2: one fused online-softmax kernel per (sequence, head)
### Intuition
One block per `(b, h)` walks the pages in order. For every tile of 64 tokens it computes the scores (8 lanes per token, each lane summing every 8th coordinate, then a 3-step shuffle reduction), updates `m` and `l` once for the tile, and accumulates `sum p_t v_t` with one thread per output dimension (for `d < 128` several thread groups handle different tokens and are combined at the end). Page lookup is one broadcast load per token; slots past `seq_lens[b]` and table entries of `-1` are never touched.

### Implementation
```include cuda/alt_no_split.cu
```

### Complexity
Reads K and V once: `8 B*H*len*d` bytes. But there are only `B*H` blocks. In the 16 x 8 benchmark that is 128 blocks on 66 SMs: 0.91 ms, 1.9x slower than the best. In the "few sequences, long context" benchmark (`B*H = 32` blocks, each streaming 8,192 tokens serially) most of the GPU is idle: 3.4 ms, 6.4x slower, and only 80 GB/s.

## Approach 3: split the sequence across blocks (flash-decoding)
### Intuition
A reduction over the sequence can be split. Give each `(b, h)` several blocks, each owning a range of pages; each block produces its own `(m, l, acc[d])`, and a tiny merge kernel combines them with the same rescaling the online softmax uses internally: `M = max m_s`, `L = sum l_s e^{m_s - M}`, `out = (sum acc_s e^{m_s - M}) / L`. The number of splits is chosen on the host from `B*H` to put about four blocks on each SM (`max_pages` is the only bound the host knows without copying `seq_lens` back), and a block whose range is past the end of its sequence writes a neutral element (`m = -inf, l = 0`) and exits.

### Implementation
```include cuda/solution.cu
```

### Complexity
The same traffic as approach 2 plus a few kilobytes of partial results, but enough blocks to saturate DRAM: 0.49 ms (554 GB/s of the 672) and 0.54 ms (500 GB/s) for the two benchmarks. The scores use the base-2 domain (the query is pre-multiplied by `log2(e) / sqrt(d)`, so the exponential is `exp2f`).

## Performance on your GPU
```perf-table
```
The two benchmarks stream 268 MB of cache each (more than five times the 48 MB L2). Note how the same kernel is 1.9x slower without splitting when the batch is large and 6.4x slower when it is small: the split is what makes the long-context case fast.

## Common mistakes
- **No max subtraction.** With scores in the hundreds `exp` overflows to `inf` and the result is `nan`: Wrong Answer, first on the "scores in the hundreds" test (11 of 15 tests pass before it). The naive version without the max fails the same way.
- **Forgetting the `1/sqrt(d)` scale**: Wrong Answer on Example 1.
- **Assuming the pages are in order** (page index `b * max_pages + t / page_size` instead of looking it up in the block table), **ignoring the slot inside the page**, or **using head 0's keys for every head**: Wrong Answer (Example 1 for the first two; the head mix-up only shows on the first test with `H > 1`, 3 of 15 tests pass before it).
- **Running to the end of the page instead of to `seq_lens[b]`**: the unused slots of the last page hold large garbage values, so the softmax is dominated by tokens that do not exist. Wrong Answer on Example 1.
- **Not guarding the table**: reading `block_table` entries past the last page gives `-1`, a negative page index and an out-of-bounds read: Runtime Error.
- **A split-K merge that adds the partial results without rescaling by `exp(m_s - M)`**: Wrong Answer on Example 1 (it has two splits). A split that drops its last page (an off-by-one in the range) is caught from the first test with many pages per sequence.
- In the dense version, copying `len - 1` tokens per sequence: Wrong Answer.

## Going further
- Real servers (vLLM's PagedAttention, FlashInfer, FlashDecoding) use the same structure, with fp16/bf16 or fp8 caches (half or a quarter of the bytes), grouped-query attention where several query heads share one K/V head ([Problem 80](#/arena/grouped-query-attention); then each loaded K tile serves several query heads), and vectorized 16-byte loads. This solution reads scalars; float4 loads would help when `d` is a multiple of 4.
- The allocator that hands out pages, and the append and free operations, are a design problem of their own: [Problem 115](#/arena/kv-cache-manager).
- Prefix sharing (several sequences pointing at the same physical pages) is tested here; copy-on-write for the page that a sequence is about to modify is the part this kernel never sees.
