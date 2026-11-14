Write a program that computes **shortest hop distances** from one source vertex in a directed graph, with breadth-first search (BFS).

The graph has `V` vertices numbered `0 .. V-1` and is given in **CSR** (compressed sparse row) form: the out-neighbours of vertex `v` are `col_idx[row_ptr[v]] .. col_idx[row_ptr[v+1]-1]`. `row_ptr` has `V + 1` entries and `col_idx` has `E` entries. Edges are directed: an edge `v -> u` lets the search go from `v` to `u`, not back. Write to `dist[v]` the minimum number of edges on a path from `source` to `v`; `dist[source] = 0`, and `dist[v] = -1` if `v` cannot be reached.

The graph can contain **self-loops** (`v -> v`) and **duplicate edges** (the same `v -> u` listed several times), the neighbours of a vertex are in no particular order, vertices can be **isolated** (no edges at all), the source itself can have no out-edges, and parts of the graph can be unreachable. The output is compared exactly.

BFS is the standard test of how well you handle *irregular* parallelism: the work per level is unknown in advance, a vertex can be discovered by many threads in the same level, vertex degrees range from 0 to millions, and graphs differ hugely in shape. A random graph is explored in about ten levels, each with millions of vertices; a road-like graph or a long path takes thousands of levels with a handful of vertices each, where the cost of *launching* each level matters more than the work in it. The performance tests contain both.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `row_ptr` and `col_idx` must not be modified. `dist` is uninitialized when `solve` is called: you must write all `V` entries (including the `-1`s).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (`col_idx` may be a pointer to an empty array when `E = 0`).
- Concurrent threads may discover the same vertex in the same level. Writing the same value `level + 1` from several threads is harmless for `dist`, but putting a vertex into a frontier queue twice (or losing it) is not; decide how you make each vertex enter the frontier exactly once. Writing a *different* distance than the true one (e.g. from a thread that is a level ahead of the others because the levels were not separated by a grid-wide barrier) gives a Wrong Answer, and a data race in shared memory is reported as Race Detected.

## Constraints
- 1 ≤ V ≤ 5,000,000; 0 ≤ E ≤ 100,000,000; 0 ≤ source < V
- 0 ≤ col_idx[i] < V; `row_ptr[0] = 0`, `row_ptr[V] = E`, non-decreasing
- The longest shortest path in a test is at most 27,000 edges
- Performance is measured on a random graph with V = 4,000,000 and E ≈ 32,000,000, on a 1024 x 1024 grid (2,046 levels), on a path of 18,000 vertices (17,999 levels), and on a skewed-degree graph with V = 1,000,000 and E ≈ 39,000,000
