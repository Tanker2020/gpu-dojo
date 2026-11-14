Write a program that computes one **decoding step of attention over a paged key/value cache**, the core kernel of LLM serving systems such as vLLM.

When a language model generates text, every new token (the *query*) attends to the keys and values of all the previous tokens of its sequence. Serving many sequences of different, growing lengths from one pool of GPU memory is easiest if the KV cache is cut into fixed-size **pages** of `page_size` tokens that can sit anywhere in the pool: sequences then grow without being moved, and finished sequences give their pages back. The price is an indirection: each sequence has a **block table** that lists, in order, the physical page that holds each logical page.

Concretely, for sequence `b` (`0 ≤ b < B`) and head `h` (`0 ≤ h < H`), with `n = seq_lens[b]` cached tokens, let token `t` (`0 ≤ t < n`) live in physical page `block_table[b*max_pages + t/page_size]` at slot `t % page_size`; its key is the `d` floats `K_cache[((page*page_size + slot)*H + h)*d ...]` and its value is at the same position in `V_cache`. The query is `Q[(b*H + h)*d ...]`. Compute

`output[b][h] = Σ_t softmax_t( q · k_t / √d ) · v_t`

over the `n` tokens of the sequence (a standard softmax with the usual scaling `1/√d`).

Things to be careful about, all of which the tests exercise:
- **Page order.** The physical pages of one sequence are not increasing and not adjacent. Some tests list them in decreasing order, and some sequences share physical pages (a common prompt prefix) or even list the same physical page twice.
- **The last page is partial.** Only the first `n − (pages−1)·page_size` slots of the last page are valid; the other slots contain garbage (large numbers in the tests). Entries of the block table beyond the last used page are `-1` and must never be dereferenced.
- **Different lengths.** One launch serves sequences of length 1 up to `max_pages·page_size`.
- **Large scores.** Dot products in the hundreds make `exp` overflow unless the softmax is computed stably.

The reference accumulates in double; the checker uses `atol = 2·10⁻⁴`, `rtol = 10⁻³`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration. All arrays are device pointers.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Layouts (row-major): `Q`, `output`: `[B][H][d]`; `K_cache`, `V_cache`: `[num_pages][page_size][H][d]`; `block_table`: `[B][max_pages]` ints; `seq_lens`: `[B]` ints, each ≥ 1.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- A cached token's key and value are read from memory exactly once in an efficient implementation; materializing the scores for the whole sequence in global memory, or copying the pages into a contiguous buffer first, costs extra traffic and is what the performance test is measuring.

## Constraints
- 1 ≤ B ≤ 64; 1 ≤ H ≤ 32; 1 ≤ d ≤ 128; 1 ≤ page_size ≤ 64; 1 ≤ max_pages ≤ 2,048; 1 ≤ seq_lens[b] ≤ max_pages · page_size
- 0 ≤ block_table entry < num_pages for used entries, −1 for unused ones; the cache holds at most 2 · 10⁸ floats per tensor
- Performance is measured with (B, H, d, page_size, max_pages) = (16, 8, 128, 16, 128) and (2, 16, 128, 16, 512), every sequence at full length
