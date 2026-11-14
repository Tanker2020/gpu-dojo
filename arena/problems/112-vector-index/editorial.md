## Overview
A vector index is a **resident dataset with a batched query path**. Two design decisions carry the problem. First, residency: every vector crosses PCIe exactly once, when it is added, and lives in device memory in numbered *slots* so that removing and replacing never moves data. Second, batching: scoring many queries against many vectors is a **matrix product**, and selecting the top-`k` of each row is a **segmented selection**; done as such, the search is limited by device bandwidth, not by launches or by one thread's patience.

The kernels are the familiar ones (tiled GEMM from [Puzzle 16](#/puzzles/p16_matmul_tiled), a block-wide argmax). The new part is the bookkeeping that makes removal, replacement and reuse cheap.

## Clarifying the requirements
- *Access pattern:* the index changes in batches (adds, removes, replacements) and is searched by a few queries at a time. Searches read the whole index; an update touches a few rows.
- *What dominates cost?* Moving the index over PCIe. The benchmark index is 105,000 vectors of 64 floats = **27 MB**; at the measured pageable rate (17.9 GB/s) uploading it costs about 1.5 ms *per search*, many times the 0.24 ms that the search itself takes on the GPU (measured below). So the limit `h2d <= 1.25 x payload + 256 KB` is the heart of the problem: a design that re-uploads the index for each search is rejected (**Resource Limit Exceeded** already on a 500-vector index).
- *Which limits bind?* Peak device memory is `4 x vec_bytes + 200 B x peak_live + ...`: the vectors, their ids, the 32 x n score buffer for one query tile (128 B per slot), and geometric-growth headroom. The "Churn" test removes 250 and adds 250 vectors a hundred times: a design that never reuses freed slots needs 8.1 MB where the budget is 3.2 MB.
- *Semantics the tests pin down:* ties go to the lower **id** (not the lower slot), a replaced id uses its new vector, `k` may exceed the number of vectors (pad with id -1, score 0), removing an absent id is a no-op. Vectors and queries are small integers, so every score is exact and ids and scores are compared with `==`.

## Design 1: resident vectors, one thread per query for the selection
```include cuda/naive.cu
```
The storage is the same as in Design 2 (slots, an id array with `-1` for a free slot, a host-side `id -> slot` map, a free list). The search is the direct reading of the definition: one thread per (vector, query) pair computes a dot product (the row is read with stride `dim`, so a warp touches 32 different rows: poor coalescing), and then **one thread per query** scans its whole row of scores keeping a sorted list of the `k` best. Correct and inside all the limits, but on the benchmark the selection kernel takes **13 ms per tile of 32 queries** (a 48-query search has 2 tiles and keeps just 32 and 16 threads busy while scanning 105,000 scores each), 94% of the 143 ms total.

## Design 2: tiled product plus a two-stage block-wide top-k
```include cuda/solution.cu
```
- **Slots.** `d_vecs[slot * dim ...]` and `d_ids[slot]` (`-1` = free). The host remembers `id -> slot` and a free list. `add` picks a slot per vector (the old one for a replaced id, a free one, or a new one at the end), uploads the vector rows, ids and slot numbers, and one `k_scatter` kernel moves each row into place. `remove` marks slots free (`k_kill`) and pushes them on the free list; no data moves. Capacity grows geometrically with a device-to-device copy, so the host never sees the vectors again and allocations stay `O(log n)`.
- **Scores.** `k_scores` is the shared-memory tiled product from Puzzle 16 with a 32 x 32 tile: 32 queries by 32 vectors per block, so each vector row is fetched from DRAM once per tile of 32 queries instead of once per query, and the reads are coalesced. Free slots get `-inf`. Queries are processed in tiles of 32 so the score buffer is 32 x n floats (13 MB here), not q x n.
- **Selection in two stages.** `k_seg_topk` gives each block 2048 scores (8 per thread, in registers) and runs `k` rounds of a block-wide argmax with ties broken by the lower **id**, writing the `k` winners of the segment. `k_final_topk` selects the best `k` of the `n/2048 x k` segment winners of a query. The score row is read from memory once; the many-round argmax works on registers and on a few hundred candidates.
- One scratch buffer holds queries, outputs, scores and candidates; it grows geometrically, so the searches allocate nothing in steady state.

## Resource & performance analysis
```perf-table
```
Benchmark: 105,000 vectors x 64 (27 MB), later 15,000 more (3.9 MB), five searches of 48 queries with `k = 10`, a removal of 15,000 vectors and an add of 15,000 (10,000 new, 5,000 replaced). **Design 2 takes about 14 ms, Design 1 about 143 ms** (10x). Per search, Design 2's kernels take 0.16 ms (`k_scores`, 32 queries x 105,000 vectors x 64 dims: 215 M multiply-adds per tile), 0.05 ms (`k_seg_topk`) and 0.009 ms (`k_final_topk`); the other 11 ms of the 14 are the host: hashing 150,000 ids into the `id -> slot` map, the 32 MB upload at about 18 GB/s, the device-to-device growth copies (27 MB) and the allocations. Resources card for Design 2: 31.8 MB up (the payload is 31.3 MB: vectors, ids, queries; the extra 0.5 MB are the slot numbers), 19 KB down (exactly the results), 10 allocations, 73 MB peak device memory for a 27 MB index plus a 13 MB score tile.

## Trade-offs and alternatives
- **Fuse the product and the selection** (as FAISS does for flat indexes): keep each query's running top-`k` in registers/shared memory while streaming over the vectors, and never write the score matrix. Less memory traffic, a much more intricate kernel; worth it when `n` is in the tens of millions.
- **Tensor cores / half precision** for the product (and 8-bit quantization of the vectors) multiply the throughput; this problem keeps `float` so that integer-valued tests have exact scores.
- **Approximate indexes** (IVF clusters, product quantization, graph indexes like CAGRA/HNSW) skip most of the vectors; they need training/construction and return *approximate* neighbours, which this exact-search contract does not allow.
- **Compaction instead of free lists:** removing by moving the last row into the hole keeps the array dense (no dead slots to score), at the cost of a gather kernel and an id-map update per removal; with up to 50% dead slots the free-list scan wastes up to half the product, which is why a long-running index re-compacts when the dead fraction is high.
- **Batching queries across requests** helps the GPU (the product reads the index once per tile of queries); the API here gives you the batch.

## Common mistakes
- Re-uploading the index (or a host mirror of it) for each search: **Resource Limit Exceeded** (`h2d_bytes = 1.63 MB, but at most 1015.30 KB`).
- Tie-break by slot, or by the higher id: **Wrong Answer** (`got id 20 score 1, expected id 10 score 1 (equal scores: the LOWER id must come first)`).
- `remove` that only forgets the id on the host and leaves the vector scoreable: **Wrong Answer** (a removed id wins the search).
- Appending a new slot when an id is added a second time instead of replacing: **Wrong Answer** (the stale vector still scores 6 while the replacement is -2).
- Never reusing freed slots: the array grows with every add, **Resource Limit Exceeded** on `device_bytes_peak` in the churn test.
- Leaving the score/candidate scratch or the staging buffer allocated in `index_destroy`: **Memory Leak**.
- Not padding with `id = -1, score = 0` when `k` exceeds the live count: **Wrong Answer** on the small-index tests.

## Going further
FAISS (`IndexFlatIP` on GPU, `GpuIndexIVFPQ`), RAFT/cuVS and the CAGRA paper are the production versions of this problem. The slot design is the same one that vLLM-style KV caches and sparse-matrix builders use for variable populations; the later design problem on paged KV caches builds on exactly this "fixed-size slots plus a free list" idea.
