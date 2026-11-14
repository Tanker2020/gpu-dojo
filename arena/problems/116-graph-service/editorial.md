## Overview
A graph query service is a **residency and batching** problem before it is a graph algorithm. The graph is megabytes to gigabytes, queries are a few bytes each: upload the graph once, keep it, and answer *batches* of queries while sharing as much work between them as the hardware allows. The algorithmic idea that makes sharing possible is the **bit-parallel multi-source BFS**: carry 64 searches in one 64-bit word per vertex, so a single sweep over the edges advances all 64.

## Clarifying the requirements
- *Access pattern:* the same CSR is read by every query, in an irregular pattern (a BFS level touches neighbours all over memory); query batches are large (hundreds to thousands) but each query is only a pair of ints. The three timescales to keep apart: once per graph (upload), once per batch (transfer queries, results), once per BFS level (a kernel launch and a tiny readback).
- *What dominates cost?* For a single BFS on a graph this size the GPU is **not** the bottleneck: each level needs a launch, a kernel of tens of microseconds and a host round trip to learn whether to continue, and a query needs about 5 levels. Done one query at a time that is 5,000 launches and 4,000 synchronisations for 1,152 queries. Sharing levels between queries removes almost all of it.
- *Which limits bind?* `h2d <= graph + queries`: the graph crosses once. `peak <= graph + 28 n + 48 q + 4 MB`: search state is `O(n)` for a whole batch, so "one visited array per query" (`q x n` bytes: 58 MB for a single 192-query batch of the benchmark) is rejected with a **Resource Limit Exceeded**. `d2h <= results + 8 per BFS level`: the host may peek at a flag per level, not download frontiers. `allocations`: scratch is allocated per graph, not per batch.
- *Semantics:* undirected CSR with duplicate edges and self-loops (harmless to BFS but they break degree-based shortcuts), unreachable targets give -1, `src == dst` gives 0, `k` can be zero or exceed the diameter, queries can repeat a source, graphs can coexist, and **scratch must be reset between batches**.

## Design 1: one search per query, host-driven levels
```include cuda/naive.cu
```
The graph is resident, the scratch (`dist`, a flag word) is reused, and every limit is met. Each query then runs the classic level-synchronous BFS: reset `dist` to -1, set the source, and per level launch a kernel in which every vertex checks `dist[v] == level` and relaxes its neighbours, a probe kernel to fetch `dist[dst]`, and a blocking 8-byte read of the flags to decide whether to continue. A graph with n = 300,000 costs 18 us per level kernel, and a query needs ~5 levels, so the batch is dominated by about 5,000 expansion launches, 4,000 probes and 4,000 host round trips.

## Design 2: 64 queries per sweep, bit-parallel and pull-based
```include cuda/solution.cu
```
- **State:** three arrays of 64-bit masks per vertex, `seen`, `frontier` and `next` (24 bytes per vertex), allocated at load time. Bit `i` of `seen[v]` means "query `i` of the current group has reached `v`". Queries are processed in groups of 64: clear the masks, seed bit `i` at `src[i]` with `atomicOr` (queries may share a source).
- **One level, pulling:** because the graph is undirected, `next[v] = (OR of frontier[u] for every neighbour u) & ~seen[v]`, then `seen[v] |= next[v]`. Each thread writes only its own vertex; there are **no atomics and no races**. A level advances all 64 searches by one hop at the cost of one pass over the 3.6 million adjacency entries (88 us on this GPU).
- **Answers:** `bfs_dist` runs a 64-thread kernel after each level: query `i` gets the current level if bit `i` of `seen[dst[i]]` just appeared. The host reads 8 bytes per level: "did anything change" and "how many queries of the group are still unanswered", so a group stops as soon as every target is found or the frontier dies (unreachable targets cost the component's depth). `khop_count` runs `k` levels (stopping early when nothing changes) and then counts, for every bit, the vertices that carry it: a warp counts 32 vertices x 32 bits with `__ballot_sync` + `__popc` and adds the totals with one `atomicAdd` per bit at the end of its span. No shared memory is needed.
- **Everything else is bookkeeping:** query ids are uploaded once per batch (`src`, `dst`), results come back in one copy, and the query buffers grow geometrically.

## Resource & performance analysis
```perf-table
```
Measured on the benchmark (300,000 vertices, 3.6 million adjacency entries, 1,152 queries): Design 2 takes about **11.5 ms**, Design 1 about **155 ms** (14x slower, tier very slow). In Design 2 the 93 level kernels cost 88 us each (8.2 ms), the counting kernels 21 us each; the rest is the one-time graph upload (15 MB at 17.9 GB/s, 0.8 ms). In Design 1 about 5,000 expansion kernels at 18 us (90 ms) plus the launches, the probes, the memsets and about 4,000 blocking readbacks account for the 160 ms. The resources card: both upload exactly the 15.6 MB graph. Design 2 peaks at 22.8 MB (the graph plus 7.2 MB of masks), makes 9 allocations and 114 memcpy calls and brings 5 KB back; Design 1 peaks at 16.8 MB (one `dist` array), makes 7 allocations but 5,037 memcpy calls (a readback per level and query). A design that gives each query its own visited array peaks at 76.7 MB against a limit of 26.9 MB and is rejected.

## Trade-offs and alternatives
- **Level count.** Bit-parallel BFS does `levels x edges` work for a group, regardless of how many queries in the group are still alive, so it is ideal for low-diameter graphs (social networks, 5 to 10 levels) and poor for path-like graphs (the 5,000-vertex path test needs 5,000 levels, i.e. 5,000 sweeps over a tiny graph, fine here, hopeless at a million vertices). Frontier-queue BFS wins on high-diameter graphs.
- **Direction optimisation.** Push (expand the frontier) is cheaper when the frontier is small, pull (as here) when it covers much of the graph; Beamer's direction-optimising BFS switches per level. Here the first and last levels waste work in the pull sweep.
- **Skew.** The thread-per-vertex pull kernel gives one thread a whole adjacency list; with hubs of degree 100,000 that thread becomes a straggler. A warp or block per high-degree vertex fixes it.
- **Directed graphs** need the reverse CSR for pulling (or push with atomics).
- **Landmarks / 2-hop labels** answer distance queries without any BFS after preprocessing; they are what real systems use when queries are many and the graph is static.
- **CUDA Graphs** could capture the level loop and remove most launch overhead for the remaining levels.

## Common mistakes
- One visited array per query (`q x n`): **Resource Limit Exceeded** on `device_bytes_peak` (the benchmark graph).
- Forgetting to clear the masks between groups and batches: **Wrong Answer** (a later query sees vertices reached by an earlier one; the 40-batch test and even Example 1 catch it).
- `1 << i` instead of `1ull << i` for the 64-bit mask: **Wrong Answer** from query 31 on of every group.
- Capping the number of levels (e.g. 64): **Wrong Answer** on the path graph (`-1` instead of 4,999).
- Stopping the group as soon as one query is answered (instead of all): **Wrong Answer**.
- Not checking `src == dst` before the first level (distance 0): **Wrong Answer**.
- Running `k - 1` levels or `k + 1` levels in `khop_count`: **Wrong Answer** on Example 1.
- Re-uploading the graph per batch, or downloading the visited masks to count them on the host: **Resource Limit Exceeded** (`h2d_bytes`, `d2h_bytes`).
- Forgetting to free the scratch in `graph_destroy`: **Memory Leak**.

## Going further
Look at Gunrock and cuGraph (frontier-based BFS, direction optimisation), at "iBFS" (bit-parallel concurrent BFS on GPUs, the idea used here) and at Ligra/GraphBLAS for the pull/push duality. For distance queries on static graphs, read about pruned landmark labelling.
