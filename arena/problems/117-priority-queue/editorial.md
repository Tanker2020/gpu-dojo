## Overview
A priority queue is the data structure that looks hardest to move to a GPU, because the heap that every textbook uses is a chain of dependent comparisons. The way out is to ask what the *operations* really need. Here a pop wants the `k` best items out of `N`, in order, and a push wants to be cheap. Both are served well by **not maintaining any order at all**: keep the items in an unsorted pool and find the top `k` by *selection*, which is a handful of streaming passes over memory, exactly what a GPU is good at.

## Clarifying the requirements
- *Access pattern:* batched pushes (thousands of items) interleaved with pops of at most 4,096; in the benchmark the queue grows from 100,000 to about 300,000 items while 1,500 or 4,096 are removed per round. Pops are small compared with the queue (about 1%).
- *What dominates cost?* Per pop we must look at (almost) every item, because any of them can be among the best. The question is how many times: a full sort touches the data `O(log^2 N)` times with a bitonic network or ~8 times (one per digit) with a radix sort; a **radix select** also touches it 8 times (one per byte of the key) but writes nothing except 256 counters, and finishes with a compaction.
- *Which limits bind?* `h2d <= pushed items` and `d2h <= popped items` (+16 B per call): the queue lives on the device. `allocations <= 16 + 4 log2(...)`: geometric growth. `peak <= 64 x peak_size + 2 MB`: two pool buffers of 8-byte keys, each up to 2x oversized by the growth policy, plus the old pair during a regrowth, fit; a design that needs `q x n` scratch does not.
- *Semantics the tests pin down:* ties are decided by the id (the lower id first) *across pushes and pops*, so selecting by score alone and breaking ties arbitrarily fails ("ties everywhere" has three distinct scores for thousands of items), popped items are really removed, ids come back after being popped, negative scores and `+-FLT_MAX` order correctly (a float's raw bits do not), `k` larger than the queue and `k = 0` are legal.

## Design 1: keep the pool sorted (re-sort when dirty)
```include cuda/naive.cu
```
Each item becomes one 64-bit **key**: the monotone integer image of the score in the high half, the complement of the id in the low half, so "better item" is simply "bigger key" and all keys are distinct. Design 1 keeps the pool sorted in descending order; a push appends and marks the pool dirty, a pop re-sorts the whole pool when it is dirty (a bitonic network in global memory, padded to a power of two), takes the first `k` keys, and moves the remainder to the front. It is correct and inside every limit, and a pop after a pop with no push in between is nearly free, but in a scheduler every pop follows a push, so every pop pays for sorting everything: 100 pops on a pool of 100,000 to 300,000 items cost about 17,000 bitonic launches.

## Design 2: unsorted pool + radix select
```include cuda/solution.cu
```
- **Keys and pool:** the same 64-bit key, stored in an unsorted device array that only ever grows by appending (push = stage the raw scores and ids in the idle spare buffer, one kernel builds the keys at the end of the pool). Two pool buffers of equal capacity ping-pong; capacity doubles when needed; the host knows the exact size, so nothing is read back to find it.
- **Radix select of the k-th biggest key:** 8 passes, most significant byte first. Pass `p` builds a 256-bin histogram of byte `p` among the keys whose higher bytes equal the prefix already chosen (a shared-memory histogram per block, then a global merge). The **last block to finish** (a ticket counter plus `__threadfence`) walks the 256 bins from the top, picks the digit that contains the `k`-th item, extends the prefix and clears the histogram: no extra launch and no host round trip per pass. After 8 passes the prefix is the threshold key.
- **Split:** one pass writes the keys `>= threshold` (at most 4,096) to a small array and the others to the spare buffer, using warp-aggregated appends (`__ballot_sync`, `__popc`, one `atomicAdd` per warp). The spare buffer becomes the pool: **removal costs nothing extra**.
- **Order the winners:** the selected keys are bitonic-sorted in one block in shared memory (only as many slots as the next power of two above `k`), then decoded to ids and scores and copied back with two small `cudaMemcpy`s.

## Resource & performance analysis
```perf-table
```
Measured on the benchmark (500,000 items pushed, 111 pops): Design 2 takes about **20 ms**, Design 1 about **49 ms** (2.4x slower). GPU time per pop in Design 2: 8 selection passes of 14.8 us (118 us for 300,000 keys: each pass reads the pool, 2.4 MB, from L2), the split 6 us, the final sort 21 us, about **150 us** in total, so the 111 pops cost 17 ms of the 20 ms, the pushes and the PCIe traffic (4 MB up, 1.6 MB down) the rest. Design 1's 17,267 bitonic launches take 2.2 us each (38 ms), the rest being the moves and the same transfers. The ratio would grow with the pool: the benchmark's pool fits the 48 MB L2, so Design 1's `O(N log^2 N)` network is cheap here; at 4 million items it is out of cache and the gap is much larger, whereas selection stays bandwidth-bound. Resource card for both: 4 MB up (push bytes), 1.6 MB down (popped items only), 8 to 11 allocations, no leak.

## Trade-offs and alternatives
- **Sort on demand with a dirty flag** (Design 1) is the right answer when pops are rare, or when most pops follow pops: the sort is amortised. **Selection** wins when pushes and pops alternate. **Both** can be combined: a small sorted "head" buffer with the best few thousand items plus an unsorted tail, selecting from the tail only when the head runs dry.
- **Bucketed queues** (a histogram of the score range, as in a delta-stepping SSSP) make pops O(bucket) when scores are bounded integers; floats with arbitrary range are what makes this problem a selection problem.
- **Fewer passes:** an 11-bit digit needs 6 passes instead of 8 and 2,048 shared-memory bins; selecting on the 32-bit score first and the id only for ties (rare in random data) cuts it to 4; sampling to estimate a pivot reduces the work to about one pass over the pool.
- **Batched heaps** (a d-ary heap whose nodes hold sorted blocks of keys) keep the top at a fixed place and push in `O(log)` block merges; they shine when the queue is huge and pops tiny.
- **Delete by id** (`decrease-key`) needs an id -> position map, a GPU hash table as in problem 111.

## Common mistakes
- Ordering ties the wrong way (higher id first), or selecting on the score only: **Wrong Answer** (`... equal scores: the LOWER id must come first`).
- Using the float's raw bits as the sort key: negatives order backwards, **Wrong Answer** in the extreme-scores test (`got -3.4e38, expected 3.4e38`).
- Not removing the popped items from the pool: **Wrong Answer** (the same ids come back).
- Returning `k` instead of the number of items popped, or not capping `k` by the size: **Wrong Answer** / **Runtime Error**.
- A "dirty" flag that is not set by a push (Design 1): **Wrong Answer**, the old order is served.
- Downloading or re-uploading the pool to sort it on the host: **Resource Limit Exceeded** (`d2h_bytes` / `h2d_bytes`).
- Growing the pool to exactly the needed size on every push: **Resource Limit Exceeded** (`allocations = 67, but at most 56`).
- Forgetting `cudaFree` of one of the buffers in `pq_destroy`: **Memory Leak**.

## Going further
Look at how GPU top-k selection is done in libraries (radix select in cub and RAFT, "Dr. Top-k"), at the delta-stepping and bucket-priority-queue schemes used by GPU graph frameworks, and at the batched-heap literature ("Parallel heap").
