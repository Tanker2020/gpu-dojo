You are building the retrieval core of a semantic-search service. Documents are embedded as vectors; a request comes with a handful of query vectors and wants, for each, the `k` stored vectors with the **largest inner product**. Vectors are added in batches, removed or replaced when documents change, and searched many times. The index is big (the whole point of the GPU is to scan it fast), the queries are small: shipping the index over PCIe for every search would cost more than the search itself. The vectors must **stay on the device**, and the index must stay compact when documents come and go.

## API
```cpp
struct Index;                                   // you define it: device storage and host-side bookkeeping

// 1 <= dim <= 128. Creates an empty index of dim-dimensional vectors.
Index* index_create(int dim);

// Adds n vectors (row-major, n x dim floats, HOST pointer) with the given ids (HOST pointer, n distinct non-negative ints).
// If an id is already in the index, its vector is REPLACED by the new one. n may be 0.
void index_add(Index* x, const float* h_vecs, const int* h_ids, int n);

// Removes the given ids. Ids that are not in the index (or repeated in h_ids) are ignored.
void index_remove(Index* x, const int* h_ids, int n);

// The number of vectors currently in the index.
int index_size(Index* x);

// For each of the q queries (row-major q x dim floats, HOST pointer; 1 <= k <= 32) writes the k vectors with the largest
// inner product <query, vector>, best first, to h_out_ids / h_out_scores (HOST pointers, q * k entries, query-major).
// Equal scores: the vector with the LOWER id comes first. If the index holds fewer than k vectors, the missing entries are
// id = -1 and score = 0. Synchronous: the arrays are complete when the call returns.
void index_search(Index* x, const float* h_queries, int q, int k, int* h_out_ids, float* h_out_scores);

void index_destroy(Index* x);
```
All functions have C++ linkage and are called from one host thread, in any order. Several indexes can exist at the same time (one at a time in the judge's sequences).

## Requirements
### Functional
- `index_search` returns exactly the top-`k` list described above for the vectors currently in the index (after all adds, replaces and removes). Removed ids never appear; a replaced id is scored with its new vector.
- The test vectors and queries contain small integers stored as floats, so every inner product is an exact integer: ids **and** scores are compared for equality. Ties are frequent (one test uses components in `{-1, 0, 1}`), so the tie-break rule matters.

### Non-functional
- Judge-enforced budget (see the resources card), with `peak_live` the most vectors alive at once and `vec_bytes = peak_live · dim · 4`:
  - host→device traffic at most `1.25 ×` the bytes you are given (vectors and ids on `index_add`, queries on `index_search`, ids on `index_remove`) plus 256 KB: **no re-upload of the index**,
  - device→host traffic at most the bytes of the search results (`8` per result, `4` for `index_size`) plus 64 bytes per call plus 4 KB,
  - peak device memory at most `4 × vec_bytes + 200 × peak_live + 4 × (largest batch in bytes) + 2 MB`,
  - at most `16 + 6 × ceil(log2(peak_live + q_max + 2))` device allocations, also over long add/remove cycles,
  - at most `6 × calls + 16` memcpy calls,
  - no device memory left allocated after `index_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence with 105,000 vectors of dimension 64, five searches of 48 queries (`k = 10`) and the adds, removes and replacements between them, including `index_create` and `index_destroy`.

## Example
```
index_create(dim = 2)
add(vectors = [[1,0],[0,1],[1,1]], ids = [10,20,30])
search(queries = [[1,1]], k = 2)   -> ids [30, 10], scores [2, 1]       (scores: id 10 -> 1, id 20 -> 1, id 30 -> 2; the tie goes to the lower id)
remove([30])
search(queries = [[1,1]], k = 2)   -> ids [10, 20], scores [1, 1]
size()                              -> 2

index_create(dim = 1)              (second example)
add(vectors = [[3]], ids = [5])
search(queries = [[2]], k = 3)     -> ids [5, -1, -1], scores [6, 0, 0]
add(vectors = [[-1]], ids = [5])   (id 5 is replaced)
search(queries = [[2]], k = 1)     -> ids [5], scores [-2]
remove([5, 99]); size() -> 0
search(queries = [[2]], k = 1)     -> ids [-1], scores [0]
```

## Constraints
- 1 ≤ dim ≤ 128
- 1 ≤ k ≤ 32
- 0 ≤ n ≤ 1,000,000 vectors per add; 1 ≤ q ≤ 4,096 queries per search
- At most 2,000,000 vectors alive at once; ids are in [0, 2,147,483,646]
- Components of vectors and queries are integers with |component| ≤ 4 in the tests
