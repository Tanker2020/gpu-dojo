You are building the ready-queue of a job scheduler (or the frontier of a best-first search) that handles millions of items: jobs arrive in **batches** with a priority score, and the dispatcher repeatedly takes the **best k** of everything currently waiting. A binary heap is the textbook answer on a CPU, but a heap is inherently sequential. On a GPU the useful questions are different: do you need the whole queue *sorted*, or only the top `k`? How much does it cost to push a batch? What happens when the batches keep arriving while the best items are being removed?

The queue is an ordinary max-priority queue over `(score, id)` items, driven from the host with plain arrays. The judge compares every pop with a `std::set` reference.

## API
```cpp
struct PQ;                                     // you define it: the device-resident items and whatever bookkeeping you need

PQ* pq_create();                               // an empty queue

// Adds n items (h_scores[i], h_ids[i]). HOST pointers valid only during the call. n may be 0. Scores are finite floats (never -0.0,
// never NaN/inf). Ids are non-negative ints and UNIQUE among the items currently in the queue (an id may come back after it was popped).
void pq_push(PQ* q, const float* h_scores, const int* h_ids, int n);

// Removes the best min(k, size) items and writes them, best first, to h_out_ids / h_out_scores (HOST arrays with room for k entries);
// returns how many items were removed. "Best": the higher score first; items with EQUAL scores: the LOWER id first.
// 0 <= k <= 4096. Entries past the returned count are not looked at. Synchronous.
int pq_pop_top(PQ* q, int k, int* h_out_ids, float* h_out_scores);

int pq_size(PQ* q);                            // items currently in the queue

void pq_destroy(PQ* q);                        // frees everything
```
All functions have C++ linkage and are called from one host thread, in any order.

## Requirements
### Functional
- `pq_pop_top` returns exactly the `min(k, size)` best items in the order above and removes exactly those; the next pop continues with the rest. Pushing after a pop must see the correct state: a new item that beats everything already popped is returned by the next pop.
- Ties are real: scores come from small sets of values in several tests, so many items share a score and the order is decided by the id.
- `pq_pop_top(q, 0, ...)` and a pop on an empty queue return 0 and change nothing.

### Non-functional
- Judge-enforced budget (see the resources card). With `peak_size` = the most items in the queue at any moment, `max_batch` = the largest `n` or `k` of any call, `in_bytes` = `8` bytes per pushed item, `out_bytes` = `8` bytes per popped item:
  - host→device traffic at most `in_bytes + 4 KB`: **the queue never makes a round trip through the host**,
  - device→host traffic at most `out_bytes + 16 * calls + 4 KB`,
  - peak device memory at most `64 * peak_size + 2 MB`,
  - at most `16 + 4 * ceil(log2(peak_size + max_batch + 1))` device allocations over the whole run (geometric growth, not one allocation per push),
  - at most `3 * calls + 16` memcpy calls,
  - no device memory left allocated after `pq_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a scheduler run: 100,000 items are pushed, then 100 rounds of "push 4,000 items, pop the best 1,500" (and a pop of 4,096 every tenth round), about 300,000 items in the queue at the end; `pq_create` and `pq_destroy` included.

## Example
```
pq_create()
push(scores = [3, 1, 4, 1, 5], ids = [10, 11, 12, 13, 14])
pop_top(2)   -> ids = [14, 12], scores = [5, 4]
push(scores = [4], ids = [9])
pop_top(3)   -> ids = [9, 10, 11], scores = [4, 3, 1]       (the new 4 beats the old 3; of the two 1s the LOWER id, 11, comes first)
size()       -> 1                                           (only id 13 is left)

pq_create()                                                 (second example)
push(scores = [2, 2, 2, 2], ids = [7, 3, 9, 5])
pop_top(2)   -> ids = [3, 5]                                (all scores equal: the lowest ids first)
pop_top(10)  -> ids = [7, 9]    returns 2                   (fewer items than k)
pop_top(1)   -> returns 0                                   (the queue is empty)
size()       -> 0
```

## Constraints
- 0 ≤ n ≤ 1,000,000 per push
- 0 ≤ k ≤ 4,096 per pop
- At most 4,000,000 items in the queue at once
- Scores are finite floats (never -0.0); ids are unique among the live items, 0 ≤ id < 2^31 - 1
