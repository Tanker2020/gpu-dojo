## Overview
A KV cache is a memory-management problem wearing an attention kernel. The attention math is a few lines; what decides whether a server fits 20 or 200 conversations on a GPU is **how the cache is laid out and recycled**. The paged design makes the pool a set of equal pages, gives every sequence a list of page ids, and turns allocation into pushing and popping a free list on the host. The device only ever sees the pool, a staging buffer, the page table of the sequence being touched, and some scratch.

## Clarifying the requirements
- *Access pattern:* two very different calls. `kv_append` is bulk and rare for a prompt (thousands of tokens), tiny and frequent for decoding (one token). `kv_attend` is the hot call: one query per head against *all* cached tokens, so it reads the whole sequence (1,500 tokens x 8 heads x 64 dims x 8 bytes = 6 MB) to produce 2 KB.
- *What dominates cost?* Attention with a single query is **memory-bound** (every key and value is read once, with almost no reuse), so the goal is to keep the memory system busy: 6 MB per call is about 10 us at 600 GB/s, which is small enough that launch overhead and parallelism matter. A decoding step has only 8 heads, so a kernel with one block per head uses 8 of the 66 SMs.
- *Which limits bind?* `h2d <= tokens + queries + 2 x page tables`: re-sending a sequence's K/V is caught immediately. `allocations <= 12 + 4 log2(...)`: no `cudaMalloc` per call. `peak <= 1.25 x pool`: the pool is the budget, so contiguous per-sequence slabs sized for the maximum length cannot fit. The *return value* of `kv_append` and `kv_free_pages` make the allocator observable.
- *Semantics the tests pin down:* an append is atomic (a failed one allocates nothing), a freed page is reusable at once (tests fill the pool exactly, free, and append again), the last page is partial and its unused slots contain another sequence's old data, a sequence id can be reused after `kv_free_seq`, a never-seen sequence attends to zeros, and logits can be large enough to overflow a naive `exp`.

## Design 1: paged allocator, textbook attention
```include cuda/naive.cu
```
The memory side is already right: one pool, a host free list, a page table per sequence, a scatter kernel for appends, and the exact same budget as Design 2. The attention kernel is the usual three-pass formulation: **one block per head**, a thread per token computing a full dot product (the 32 threads of a warp read 32 different tokens, a stride of `heads x dim` floats apart), the scores written to global memory, a block reduction for the max, another for the sum, and finally a thread per output dimension that loops over *all* tokens serially. It is correct and inside every limit, but with 8 heads only 8 blocks run, and the last loop is `len` dependent steps long.

## Design 2: split-K attention with an online softmax
```include cuda/solution.cu
```
- **Pool and allocator:** `K` and `V` are `[page][slot][head][dim]`; `free_list` is a stack of page ids (the most recently freed page is reused first); each `SeqInfo` owns a vector of page ids and a length. `kv_append` computes the number of *new* pages it needs, compares with the stack, and only then pops pages, so a failure leaves no trace. It uploads K, V and the sequence's page table (three copies), and a **scatter kernel** writes token `old_len + i` into `page_table[pos / page_size]`, slot `pos % page_size`.
- **Stage 1 of attention** (`k_attn_part`): the grid is `(chunks of 128 tokens, heads)`; each warp walks tokens `warp, warp+4, ...` of its chunk, the 32 lanes cover the head dimension (4 elements per lane for `dim = 128`, coalesced, no divergence), a warp shuffle reduces the dot product, and the warp keeps an **online softmax** state `(m, l, acc)`: when a larger score appears the old state is rescaled by `exp(m_old - m_new)`. The four warps of the block are merged in shared memory into one partial `(m, l, acc[dim])` per (chunk, head). Only `t < len` is ever read, so stale slots of the last page cannot leak in.
- **Stage 2** (`k_attn_merge`): one block per head combines the chunks' partials with the same rescaling. This split-K structure turns 8 independent problems into `8 x len / 128` blocks, enough to fill the machine for long contexts, and the max-subtraction makes logits of 200 harmless.
- **Host side:** `q`, the page table and the partial results use preallocated buffers; staging and the page-table buffer grow geometrically; there is no `cudaMalloc` on the decode path.

## Resource & performance analysis
```perf-table
```
Measured on the decoding benchmark (32 sequences, 120 steps, 3,840 appends + 3,840 attends): Design 2 takes about **185 ms**, Design 1 about **900 ms** (4.9x slower, tier slow). Profile (nsight systems): Design 2's `k_attn_part` takes **23 us** on average per call (about 6 MB read, roughly 260 GB/s), the merge 2 us, the scatter 1.3 us; Design 1's attention kernel takes **194 us**, 8x more, and everything else is identical. The rest of Design 2's time is PCIe and API calls: the benchmark uploads 307 MB (the prefill of the 36 sequences, 17.9 GB/s pageable, about 17 ms), downloads 7.9 MB, and issues 23,232 memcpy calls of about 2.4 us each (the three small copies per decode step: 3,840 x 6). The resources card is the same for both designs: 352 MB peak (the 8 x 16 x 5,200-page pool is 340 MB), 10 allocations, 0 leaked. A design that kept K/V contiguous per sequence would need the *maximum* length for each of the 32 sequences, several times the pool.

## Trade-offs and alternatives
- **Page size.** Large pages waste memory in the last page (on average half a page per sequence) but keep page tables short; page size 1 wastes nothing and makes every token a gather. 16 is the common choice (vLLM uses 16).
- **Device-resident page tables.** Uploading the table with every call costs 4 bytes per page (a 1,500-token sequence: 376 bytes). A production engine keeps all tables in one device array that is patched on append, and lets one launch serve a whole batch of sequences (the kernel finds its table by `blockIdx`): that removes the per-call latency, which dominates here.
- **Batching the decode step.** One kernel launch for all 32 sequences instead of 32 launches is the next 10x; the API here keeps one call per sequence.
- **Prefix sharing** (several sequences pointing at the same pages, reference-counted) is what makes beam search and system prompts cheap; it adds a reference count to the allocator and copy-on-write when a shared page gets appended to.
- **Quantised KV** (fp8/int8 with per-page scales) halves the pool and the attention traffic.

## Common mistakes
- Attending to the whole last page, or to `pages x page_size` tokens: **Wrong Answer** (stale slots; the "freed pages are reused" test fills the pool with large values first, and Example 1 already fails).
- Assuming a sequence's pages are contiguous (`first_page + t / page_size`): **Wrong Answer** in the interleaved-sequences test.
- Not returning pages in `kv_free_seq`, or taking pages before knowing the append fits: **Wrong Answer** (`kv_free_pages() = 0, expected 2`, or an append that returns 0 although pages exist).
- `exp(score)` without subtracting the maximum: **Wrong Answer** with `nan` in the huge-logits test.
- Forgetting the `1/sqrt(dim)` scale: **Wrong Answer**.
- Keeping a stale length when an id is reused after `kv_free_seq`: **Wrong Answer** (the new sequence attends over old tokens).
- Re-uploading a sequence's K/V on each attend, or allocating scratch in each call: **Resource Limit Exceeded** (`h2d_bytes`, `allocations`).
- Not freeing the pool/staging buffers in `kv_destroy`: **Memory Leak**.

## Going further
Read how vLLM's PagedAttention and FlashDecoding (split-K over the sequence, as above) organise exactly this, and how TensorRT-LLM and SGLang add prefix caching (a radix tree over page tables) on top of the same allocator.
