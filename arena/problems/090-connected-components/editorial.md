## Overview
A **connected component** is a maximal set of vertices that can reach each other. Computing them is not a "level by level" problem like [BFS](#/arena/bfs): there is no source and no frontier, every vertex is a starting point. All `E` edges can be processed at once, and the only question is how the information "u and v are in the same component" spreads. Three answers, in increasing order of cleverness:

1. **Label propagation**: every vertex holds a label, every edge copies the smaller label across. Information moves one edge per round, so the number of rounds is the diameter of the largest component. Fine for a random graph (diameter around 15), hopeless for a path or a grid.
2. **Hook and jump** (Shiloach-Vishkin): keep a *parent pointer* per vertex so the labels form trees. Edges "hook" one tree under another; *pointer jumping* (`parent[v] = parent[parent[v]]`, which halves the distance to the root) flattens the trees. Rounds are logarithmic in practice, but every round is several kernels with host round trips.
3. **Union-find with atomics**: process every edge exactly once, directly. Find the two roots; if they differ, link the larger under the smaller with `atomicCAS`; if the CAS loses a race, continue from the winner's pointer. One kernel for all edges, no host loop.

The checker accepts any labelling that is a relabelling of the true partition and rejects a merge and a split alike, so you are free to choose the label values (the solution uses the smallest vertex of each component).

## Approach 1: label propagation
### Intuition
`labels[v] = v` at the start. In each round, for every edge `(u, v)` the larger of the two labels is replaced by the smaller one (`atomicMin`, in both directions), and a flag says whether anything changed. The host reads the flag after every round and stops when a round changes nothing.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(E)` per round and up to `diameter` rounds: `O(E * diameter)`. A random graph has a small diameter (about 15 hops at this density), so it finishes in a modest number of rounds (9.8 ms for 16 million edges). The 2,048 x 2,048 grid has diameter 4,094 and takes about 550 ms, and the path 0 - 1 - ... - 29,999 (diameter 29,999) takes about 200 ms, i.e. at most 6 microseconds per round: a launch plus a blocking copy of the flag, with almost no work in the round itself (the order in which threads see each other's `atomicMin` updates lets a label travel more than one hop in a round now and then, so the exact round count is not fixed). On the star (diameter 2) it is the fastest approach of all (0.2 ms): this is the one graph shape where it wins.

## Approach 2: hook and jump
### Intuition
Keep `parent[v] <= v`. Hook: for every edge, look at the two *parents* `pu` and `pv`; the larger one gets the smaller one as its own parent (`atomicMin(&parent[pv], pu)`). Jump: set `parent[v] = parent[parent[v]]` for all `v`, until no vertex changes (the trees are now stars). Repeat hook and jump until a hook changes nothing. Every pointer stays inside the vertex's component, which is why merging can never happen, and every round merges trees, so the number of rounds does not depend on the diameter.

### Implementation
```include cuda/alt_hook_jump.cu
```

### Complexity
`O(E + V)` per round (hook) plus several `O(V)` jump passes, `O(log V)` rounds. The cost is the control flow: each jump pass and each hook pass is followed by a `cudaMemcpy` of a flag. 4.4 ms on the random graph, 1.2 ms on the grid (a few rounds, not 4,094), 0.11 ms on the path, and 0.5 to 1.1 ms on the star (it varied between runs). The final trees must be flattened to stars before returning: stopping after one jump pass is Wrong Answer (below).

## Approach 3: union-find with `atomicCAS` and path halving
### Intuition
One kernel handles all edges. For edge `(u, v)`: walk up from each end to its root (`find`); while the roots differ, hook the **larger** root under the **smaller** with `atomicCAS(&parent[big], big, small)`. If the CAS fails, `big` already has a new parent (somebody else linked it): continue from that parent. Always hooking larger under smaller guarantees that every parent is smaller than its child, so no cycle can form, however the threads interleave, and the root of a finished tree is the smallest vertex of its component. While walking up, each step also sets `parent[x]` to the grandparent (**path halving**), so trees become flat as a side effect and the cost of a `find` stays small even on a path. Once the hooking kernel is done, a second kernel points every vertex directly at its root.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(E * α(V))` work in theory (inverse-Ackermann, with the halving), a handful of memory accesses per edge in practice: 3.8 ms for 16 million random edges (random access to `parent`, no host round trip) and 1.0 to 1.1 ms on the grid; the path takes 0.07 ms and the star 0.39 ms. Three launches in total (`init`, `hook`, `flatten`), no host synchronization.

**Two races are hiding in this solution.** (1) Path halving writes from different threads are *stale* writes: a thread that read `parent[p]` earlier may write that older (still valid, but higher) ancestor into `parent[x]` after another thread has already written something better. That is harmless while hooking (every value is an ancestor) but fatal in the *final* pass: if `flatten` used the writing `find`, a stale write could land after the final `parent[v] = root` store of another thread and the label would be a non-root ancestor, which splits the component. The final pass therefore walks up read-only. (2) Writing the grandparent when the parent is already the root changes nothing but still costs a write; on a star, every one of 4 million edges does it to the same address, and skipping that write (`if (g != p)`) took the star from 1.95 ms to 0.39 ms and the random graph from 5.3 ms to 3.9 ms.

Measured and rejected: an `atomicMin` pre-pass (every edge points its larger end at the smaller one) so the union-find starts from shallow trees. It made everything slower (grid 1.0 to 4.2 ms, star 1.9 to 3.4 ms in the runs where it was tried) because the atomics on high-degree vertices serialize.

## Performance on your GPU
```perf-table
```
The GB/s column counts `8E + 8V` bytes and is a lower bound on the traffic: the accesses to `parent` are random and the 8M-vertex array (32 MB) lives partly in L2. Which approach wins depends on the graph: label propagation on the star, hook and jump close to the best on the grid, union-find ahead on the rest and the only approach with no host round trip. The solution is the reference, so the table shows it at 1.00x; label propagation is thousands of times slower on the path and grid.

## Common mistakes
- **Racy plain stores instead of `atomicCAS`** (`old = parent[a]; parent[a] = b;`): two threads can both "win" a root, one link is lost, and the component is split. Wrong Answer on the first random sparse test (6 of 23 pass). Not retrying after a lost CAS has the same effect (also 6 of 23).
- **Not flattening at the end** (labels are the raw `parent` values): vertices at depth 2 or more carry a non-root label, which splits the component: Wrong Answer on Example 2. Flattening with the *writing* `find` is the subtle version (see above): it fails only when two threads interleave badly, here on the long path test (11 of 23 pass). That is a timing race, so it is reproducible here but not guaranteed to be on another GPU.
- **Hooking the smaller root under the larger** (forgetting the swap), or any scheme in which parents can point upward: parent pointers can form a cycle and `find` never returns: Time Limit Exceeded.
- **Using one endpoint twice** (`find(eu[e])` and `find(eu[e])`), hooking everything to vertex 0, or skipping the last edge: Wrong Answer on Example 1 or 2. A grid-stride loop is needed when the grid is capped: without it the edges beyond the first `blocks * 256` are never processed, which the first tests (small `E`) do not notice; Wrong Answer on the 1,000,000-vertex test.
- **Not initializing `parent`**: the first `find` follows garbage, Runtime Error.
- **Label propagation in one direction only** (the smaller label only flows from `eu` to `ev`): edges listed backwards never carry a label, Wrong Answer on Example 2. Giving up after 100 rounds: Wrong Answer on the first long path.
- **Hook and jump: stopping when the hook changes nothing without having flattened** (one jump pass per round), or checking only `labels[u] == labels[v]` for edges: vertices still point at non-roots, Wrong Answer.

## Going further
- **Afforest** and **ECL-CC** (the sources of the idea above) sample a few edges per vertex first, identify the largest component, and then skip every vertex already inside it, so the bulk of the graph is touched once; this matters on social graphs where one component holds almost everything.
- **FastSV** reduces the memory traffic of Shiloach-Vishkin; cuGraph and Gunrock ship GPU variants. Strongly connected components of a *directed* graph are harder (forward-backward and coloring algorithms).
- The union-find structure is the same one Kruskal's minimum spanning tree and Boruvka's algorithm use, and image segmentation uses the grid case (label the connected regions of a binary image). See also [Breadth-First Search](#/arena/bfs) for the level-synchronous view and [Problem 116](#/arena/graph-service) for components on a resident graph.
