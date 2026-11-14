You are building the memory manager of an LLM inference server. Hundreds of conversations ("sequences") are decoded at the same time; each one owns a growing list of **keys and values** (the KV cache) that every new token must attend to. The sequences have wildly different lengths and finish at unpredictable moments, so giving each one a contiguous slab sized for the worst case wastes most of the GPU's memory. Production servers use a **paged** cache instead: one big pool of fixed-size pages, a page table per sequence, and an allocator that hands pages out and takes them back. Your job is that cache together with the attention kernel that reads it.

The caller is a scheduler that appends the prompt of a sequence in one call, then adds one token per decode step and asks for the attention output of the newest query. All arrays are plain host arrays; the pool must live on the device for the whole life of the cache.

## API
```cpp
struct KV;                                     // you define it: the pool, the page allocator, the sequences' page tables, scratch

// The cache: num_pages pages of page_size tokens each. A token stores, for each of `heads` heads, one key vector and one value vector of
// `dim` floats. 1 <= heads <= 32, 1 <= dim <= 128. Allocate the pool here, once: it is the whole device budget.
KV* kv_create(int num_pages, int page_size, int heads, int dim);

// Appends `tokens` tokens to sequence `seq` (created by its first append). h_k and h_v: tokens x heads x dim floats, row-major
// (token, head, dim), HOST pointers valid only during the call. A sequence of L tokens occupies ceil(L / page_size) pages, so the
// call needs ceil((L + tokens) / page_size) - ceil(L / page_size) free pages. If the free pages are not enough NOTHING changes and
// 0 is returned; otherwise `tokens` is returned. tokens = 0 does nothing and returns 0.
int kv_append(KV* kv, int seq, const float* h_k, const float* h_v, int tokens);

// Releases all pages of the sequence at once (an unknown sequence: nothing happens). The id may be used again later and then names
// a brand-new, empty sequence.
void kv_free_seq(KV* kv, int seq);

// The number of pages that are free right now.
int kv_free_pages(KV* kv);

// h_q and h_out: heads x dim floats (HOST). For every head h:
//     out[h] = sum over all cached tokens t of softmax_t( q[h] . k[t][h] / sqrt(dim) ) * v[t][h]
// where the softmax runs over ALL tokens of the sequence. An unknown or empty sequence gives zeros. Synchronous.
void kv_attend(KV* kv, int seq, const float* h_q, float* h_out);

void kv_destroy(KV* kv);                       // frees everything
```
All functions have C++ linkage and are called from one host thread, in any order. Sequence ids are arbitrary non-negative ints (they are not small or dense).

## Requirements
### Functional
- `kv_append` is **all or nothing**, and its return value is checked: it must succeed exactly when the free pages suffice. This makes the page accounting observable: pages released by `kv_free_seq` must be reusable immediately, and a failed append must not leak or consume a page.
- `kv_attend` must read exactly the tokens appended to the sequence: the unused slots of the last page hold the leftovers of whatever sequence owned that page before, and must not influence the result. Pages of one sequence are generally not contiguous in the pool.
- Results must satisfy `|got - expected| <= 1e-4 + 1e-3 * |expected|` against a double-precision reference. Logits can be large (`|q . k| / sqrt(dim)` over 100): the softmax must not overflow.

### Non-functional
- Judge-enforced budget (see the resources card). With `pool_bytes` = `8 * num_pages * page_size * heads * dim` (K and V), `tok_bytes` = the K+V bytes of the largest append, `in_bytes` = the K+V bytes of all appends plus the query bytes of all attends, `table_bytes` = `4` bytes per page of the sequence, summed over every append and attend call:
  - host→device traffic at most `in_bytes + 2 * table_bytes + 4 KB`: **tokens are uploaded once, never re-sent**; only a sequence's page table may travel again,
  - device→host traffic at most the attention outputs plus 4 KB,
  - peak device memory at most `1.25 * pool_bytes + 4 * tok_bytes + 4 MB`,
  - at most `12 * caches + 4 * ceil(log2(largest append + 1)) + 8` device allocations (`caches` = how many caches were created): no allocation per call,
  - at most `4 * calls + 16` memcpy calls,
  - no device memory left allocated after `kv_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a decoding service: 32 sequences of 1,000 to 2,000 tokens (8 heads, dim 64, page size 16) get one new token and one attention call each, 120 times, with four sequences finishing and being replaced (prefilled into freed pages) every 30 steps; `kv_create` and `kv_destroy` included.

## Example
```
kv_create(num_pages = 4, page_size = 2, heads = 1, dim = 2)
append(seq 7, k = [[1,0],[0,1],[1,1]], v = [[1,2],[3,4],[5,6]])   -> 3        (3 tokens = 2 pages)
attend(seq 7, q = [1, 0])                                        -> [3, 4]
        scores q.k/sqrt(2) = [0.707, 0, 0.707]; the weights are proportional to e^0.707, 1, e^0.707, and the weighted average of v is (3, 4)
free_pages()                                                     -> 2
append(seq 9, 2 tokens)                                          -> 2        (1 page)
free_pages()                                                     -> 1
append(seq 7, 3 tokens)                                          -> 3        (6 tokens = 3 pages: one more page)
free_pages()                                                     -> 0
append(seq 9, 1 token)                                           -> 0        (it needs a third page of its own: none free, nothing changes)
free_seq(7)
free_pages()                                                     -> 3

kv_create(num_pages = 2, page_size = 2, heads = 1, dim = 1)      (second example)
append(seq 1, 4 tokens) -> 4;  append(seq 2, 1 token) -> 0;  free_pages() -> 0;  free_seq(1);  append(seq 2, 1 token) -> 1;  free_pages() -> 1
attend(seq 2)  -> its single value (one token: the softmax weight is 1);   attend(seq 1) and attend(seq 99) -> [0]
```

## Constraints
- 1 ≤ num_pages ≤ 100,000, 1 ≤ page_size ≤ 64
- 1 ≤ heads ≤ 32, 1 ≤ dim ≤ 128
- 0 ≤ tokens ≤ 5,000 per append
- At most 20,000 tokens in one sequence in the tests; the pool holds at most 400 MB
- Keys and values are floats of magnitude at most 50; queries have magnitude at most 200
