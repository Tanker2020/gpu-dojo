## Overview
Breadth-first search explores a graph in *levels*: level 0 is the source, level `L + 1` is every not-yet-visited vertex that has an edge from a level-`L` vertex. All the work inside a level is independent, so a GPU processes one level at a time: a parallel loop over the vertices of the **frontier** (the current level) and over their edges, then a barrier, then the next level. The barrier between levels is why the standard implementation is a *kernel launch per level*, and why the **shape of the graph** decides everything:

- **Few levels, huge frontiers** (a random graph with mean degree 8 is finished in 12 levels, with millions of vertices in the middle ones): the cost is memory traffic, and load balance between a vertex with 3 edges and one with 5,000.
- **Many levels, tiny frontiers** (a path, a road network, a grid with a corner source): a level may contain 1 or 100 vertices; the cost is the *per-level overhead* (a launch plus a host round trip to find out whether the frontier is empty: about 15 microseconds), times thousands of levels.

A good solution has to be fast on both. Building blocks from earlier puzzles: a queue built with an atomic counter or a compaction ([Puzzle 19](#/puzzles/p19_filter)), claiming with an atomic ([Puzzle 21](#/puzzles/p21_histogram)), and warp-level cooperation ([Puzzle 17](#/puzzles/p17_warp_sum)).

**The race, honestly.** Many threads can discover the same vertex in the same level. If all of them write the same value `level + 1` to `dist[u]`, the final `dist` is right whoever wins (every writer stores the identical value; concurrent writes of one aligned word are atomic in hardware). What is *not* harmless is a queue: if two threads both see `dist[u] == -1` and both append `u` to the next frontier, it appears twice, is expanded twice, and a queue sized `V` can overflow. Claiming a vertex with `atomicCAS(&dist[u], -1, level + 1)` gives exactly one winner, who alone enqueues it. A topology-driven version (Approach 1) needs no queue and therefore no atomics.

## Approach 1: topology-driven, one thread per vertex, no queue
### Intuition
Every level launches a thread for **every** vertex. A thread whose vertex has `dist == level` scans its edges and writes `level + 1` to its unvisited neighbours (the benign same-value race above); a flag in global memory says "something changed", and the host copies it back after every level to decide whether to continue.

### Implementation
```include cuda/naive.cu
```

### Complexity
Per level: `O(V)` threads, plus the edges of the frontier. `O(V * levels + E)` in total. Whole-array scans are cheap when there are about 10 levels (2.3 ms on the 4M-vertex random graph, the same as the best version: reading `dist` for 4M vertices is a few microseconds' worth of bandwidth per level), and ruinous when there are many: 18,000 levels on the path cost 130 to 280 ms in repeated runs (7 to 15 microseconds per level: a launch, a memset and a blocking copy; launch-bound timings vary with the CPU). The thread-per-vertex mapping also does not balance load: on the skewed-degree graph, where a few vertices have 6,000 edges, one thread scans a hub alone, and the benchmark is 8.0 ms against 1.27 ms.

## Approach 2: frontier queue, one launch per level
### Intuition
Keep the frontier as a list of vertices so a level costs only its own edges. A warp takes one frontier vertex at a time and its 32 lanes scan the neighbours (coalesced loads of `col_idx`); `atomicCAS(&dist[u], -1, level + 1)` lets exactly one thread claim each new vertex, and the winner appends it to the next frontier with `atomicAdd` on a counter. Vertices with more than 512 edges go to a separate list and are processed by a second kernel in which the whole grid cooperates (one block per hub when there are many, all blocks on one hub when there are few). The host reads the next frontier's size after every level.

### Implementation
```include cuda/alt_launch_per_level.cu
```

### Complexity
`O(V + E)` work, each edge examined once; random reads of `dist[u]`. On the large random graph and on the skewed graph this is as fast as it gets here (2.4 ms and 1.3 ms, equal to the best version). On the path it is the slowest of the three: 270 to 295 ms for 17,999 levels, about 15 microseconds a level, because each level costs a memset, two kernel launches and a blocking `cudaMemcpy` for a frontier of one vertex.

## Approach 3: hybrid, a persistent block for small frontiers
### Intuition
When the frontier is small, do not launch anything: a single block of 1024 threads loops "expand the frontier (a warp per vertex, or the whole block on one vertex if there are fewer than 32), `__syncthreads()`, swap the two queues" level after level, as long as the frontier has at most 1,024 vertices. A `__syncthreads()` costs well under a microsecond, against about 15 for a launch plus host round trip. When the frontier grows past the threshold, the kernel returns, the host switches to the one-launch-per-level code, and when it shrinks again the persistent block takes over. The queue, the distances and the counters live in global memory, so the two regimes share the state.

### Implementation
```include cuda/solution.cu
```

### Complexity
Same `O(V + E)` work. On the path a level costs about 0.75 microseconds (13 to 19 ms for 17,999 levels), 15 to 20 times faster than a launch per level. The grid (2,046 levels with frontiers of up to ~1,000 vertices) shows the limit: 20 to 26 ms, 10 to 12 microseconds per level, because a single block with a warp per vertex processes a frontier of hundreds of vertices with long dependent chains (`row_ptr`, `col_idx`, `dist`, `atomicCAS`), so that regime is latency-bound as well. Raising the threshold to 4,096 did not help (measured on a 2048 x 2048 grid), and a bitmap for the visited test did not help either (measured, not shown). The solution runs 1,000+ levels at a time inside one kernel, which also means all memory correctness there rests on `__syncthreads()`, so the kernel is checked with racecheck.

## Performance on your GPU
```perf-table
```
The four benchmarks are chosen to separate the approaches: a random graph (12 levels, 32 M edges), a grid (2,046 levels), a path (17,999 levels), and a graph with hubs (39 M edges). The GB/s column is a crude `4E + 12V` bytes, meaningful only for the large-frontier cases (67 to 77 and 134 GB/s: BFS is limited by random access to `dist`, not by streaming `col_idx`).

## Common mistakes
- **Not initializing `dist` to `-1`** (or not setting `dist[source] = 0`): Wrong Answer on Example 1. Off-by-one level numbers (`level` instead of `level + 1`): Wrong Answer on the first test.
- **Enqueueing without claiming** (`if (dist[u] == -1) { dist[u] = level + 1; enqueue(u); }`, no `atomicCAS`): several threads enqueue the same vertex. The distances stay correct while the queue has room, so this passes small tests by luck, which makes it a good bug; the tests that expose it are the dense ones (20 vertices, 80 edges each) and the 400-parents graph, where the queue overflows. Across runs this variant gave Accepted (before the 400-parents test existed), Wrong Answer, and Time Limit Exceeded (a corrupted frontier loops forever): the verdict of a race is not reproducible.
- **Not resetting the frontier counters between levels**: the next frontier starts where the previous one ended, so the queue fills with garbage. Time Limit Exceeded in this run.
- **Missing `__syncthreads()` between levels** in the persistent block: Wrong Answer on the first multi-level test (9 of 22 pass), plus a data race for racecheck.
- **Forgetting where the frontier is after the persistent block returns** (which of the two buffers holds it), **skipping the high-degree list** (hubs never expanded), or **missing the last edge of each vertex**: Wrong Answer on the first graph with hubs or the first random graph.
- Topology-driven version: writing `level` instead of `level + 1`, or giving up early after 50 levels: Wrong Answer (the path tests).

## Going further
- **Direction-optimizing BFS** (Beamer et al.): when the frontier covers a large fraction of the graph, it is cheaper to go *bottom-up* (every unvisited vertex looks for any parent in the frontier and stops at the first) than to push every edge of the frontier.
- A **bitmap** frontier and visited set (1 bit per vertex fits in L2) are what the fastest GPU BFS implementations (Gunrock, cuGraph) use; a prefix sum over frontier degrees gives perfect edge-level load balance. CSR graphs can be partitioned across GPUs by vertex range.
- The same level-synchronous skeleton gives single-source shortest paths with unit weights, connected components, and reachability queries on a resident graph ([Problem 116](#/arena/graph-service)). The matrix-vector view (a BFS level is a sparse matrix-vector product over a boolean semiring, [Problem 51](#/arena/spmv-csr)) is the basis of GraphBLAS.
