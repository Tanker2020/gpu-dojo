You are building the query engine of a social-network service: "how many hops apart are these two people?" and "how many people are within k hops of this user?". The graph is large and changes rarely, the queries arrive in batches from the host (a ranking job asks for thousands of pairs at a time). The sensible design uploads the graph **once**, keeps it on the GPU, and answers every batch from there.

The graph is **undirected** and given in CSR form: the neighbours of vertex `v` are `col_idx[row_ptr[v] .. row_ptr[v+1]-1]`; every edge appears in the lists of both endpoints; a list may contain **duplicate** entries (parallel edges) and **self-loops**. Graphs are not necessarily connected.

## API
```cpp
struct Graph;                                  // you define it: the resident CSR graph and the per-graph search scratch

// n vertices (0..n-1), m = row_ptr[n] adjacency entries. HOST pointers (pageable), valid only during the call.
Graph* graph_load(int n, int m, const int* h_row_ptr, const int* h_col_idx);

// For every i < q: out[i] = the number of edges on a shortest path from src[i] to dst[i], or -1 if dst[i] is not reachable from
// src[i]. src[i] == dst[i] gives 0. h_src, h_dst, h_out: HOST arrays with q entries. Synchronous. q may be 0.
void graph_bfs_dist(Graph* g, int q, const int* h_src, const int* h_dst, int* h_out);

// For every i < q: out[i] = the number of vertices whose distance from src[i] is at most k (src[i] itself included).
// k >= 0 (k = 0 gives 1; k can be larger than the diameter). Same host-array conventions.
void graph_khop_count(Graph* g, int q, const int* h_src, int k, int* h_out);

void graph_destroy(Graph* g);                  // frees everything
```
All functions have C++ linkage and are called from one host thread. Several graphs can be loaded at the same time, and batches for different graphs interleave. The same graph is queried many times: whatever scratch your searches use must be reset between batches.

## Requirements
### Functional
- `graph_bfs_dist` and `graph_khop_count` must agree exactly with a plain breadth-first search on the host (the answers are integers).
- Queries inside one batch are independent: they can share a source, a source can equal its target, batches can have any size from 0 to 100,000.

### Non-functional
- Judge-enforced budget (see the resources card). With `graph_bytes` = `4 * (n + 1) + 4 * m` per load, `in_bytes` = all graph bytes plus the bytes of all queries (`8` per `bfs_dist` query, `4` per `khop_count` query), `out_bytes` = `4` per query, `levels` = the sum over all queries of (1 + the number of BFS levels that search needs, at most the eccentricity of its source), `base_bytes` = the largest total of `graph_bytes + 28 * n` over the graphs alive at the same time, `max_q` = the largest batch:
  - host→device traffic at most `in_bytes + 4 KB`: **the graph crosses PCIe once per load**, never again,
  - device→host traffic at most `out_bytes + 8 * levels + 4 KB`: the host may peek at a few bytes per level, it may not download visited sets,
  - peak device memory at most `base_bytes + 48 * max_q + 4 MB`: search state is `O(n)` for a whole batch, not `O(q * n)`,
  - at most `12 * graphs + 3 * ceil(log2(max_q + 1)) + 8` device allocations (no allocation per query or per batch),
  - at most `4 * calls + levels + 2 * graphs + 16` memcpy calls,
  - no device memory left allocated after `graph_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a random graph with 300,000 vertices and 1.8 million edges (3.6 million adjacency entries): 4 batches of 192 `bfs_dist` queries and 4 batches of 96 `khop_count` queries (k = 2 or 3), including `graph_load` and `graph_destroy`.

## Example
```
graph_load(n = 6, edges 0-1, 0-1 (twice), 1-2, 2-3, 2-2 (a self-loop), 4-5)
bfs_dist(src = [0, 0, 0, 4], dst = [3, 0, 5, 5])   -> [3, 0, -1, 1]
khop_count(src = [0, 2, 4, 5], k = 1)              -> [2, 3, 2, 2]          (vertex 2: itself, 1 and 3)
khop_count(src = [0, 3], k = 2)                    -> [3, 3]

graph_load(n = 5, edges 0-1, 1-2, 2-3, 3-0)        (second example: a square, plus the isolated vertex 4)
bfs_dist(src = [0, 1, 0, 4], dst = [2, 3, 4, 4])   -> [2, 2, -1, 0]
khop_count(src = [0, 4], k = 0)  -> [1, 1];   k = 1  -> [3, 1];   k = 10  -> [4, 1]
```

## Constraints
- 1 ≤ n ≤ 1,000,000
- 0 ≤ m ≤ 20,000,000 adjacency entries
- 0 ≤ q ≤ 100,000 per call
- 0 ≤ k ≤ 1,000,000,000
- Vertex ids in queries are valid (0 ≤ id < n)
