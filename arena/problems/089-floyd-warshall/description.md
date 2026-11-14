Write a program that computes the **shortest path between every pair of vertices** of a directed, weighted graph (the all-pairs shortest path problem, solved classically by the Floyd-Warshall algorithm).

The graph has `V` vertices numbered `0 .. V-1` and is given as a dense `V × V` matrix `W`, row-major (the weight of the edge `i -> j` is `W[i * V + j]`). Edges are **directed** (`W[i][j]` and `W[j][i]` are independent, so the graph is generally asymmetric). `W[i][i] = 0`, and `W[i][j] = INF` means that there is no edge from `i` to `j`, where

`INF = 1,000,000,000` (one billion).

Weights of existing edges are integers between `-1000` and `1000`; they can be **negative** and they can be **zero**. The graph has **no negative cycle** (no directed cycle whose weights add up to less than zero), so shortest paths are well defined.

Write to `D[i * V + j]` the length of the shortest path from `i` to `j` (the minimum, over all paths, of the sum of the edge weights; `D[i][i] = 0`), or **exactly `INF`** if `j` cannot be reached from `i`. The output is compared exactly.

Two traps are built into the INF convention. First, a vertex pair with no path must come out as `INF`, not as `INF - 5`: if `i` cannot reach `k` and `k` has an edge of weight `-5`, then `D[i][k] + D[k][j]` is `INF - 5`, which is *less than INF* and looks like a path. Second, `INF + INF = 2,000,000,000` still fits in a 32-bit `int` (the maximum is 2,147,483,647), so adding two INF entries does not overflow, but adding more than two would.

The algorithm: after step `k`, `D[i][j]` is the shortest path from `i` to `j` that uses only vertices `0 .. k` as intermediate stops. Step `k` is `D[i][j] = min(D[i][j], D[i][k] + D[k][j])` for all `i, j`, and the steps must be done in order of `k`. All `V²` updates inside one step are independent, but the `V` steps are not. The total work is `V³` relaxations, and a fast GPU version is organized like a tiled matrix multiplication.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `W` must not be modified. `D` is uninitialized when `solve` is called; you must write all `V * V` entries. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.
- Your answer must not depend on the order in which threads run: a kernel that reads entries which other threads of the same launch are rewriting must give the same answer whatever the schedule (for a fixed `k` this holds, because row `k` and column `k` do not change during step `k`).
- All device pointers are at least 16-byte aligned.

## Constraints
- 1 ≤ V ≤ 2,048
- `W[i][i] = 0`; every other entry is `INF` (1,000,000,000) or an integer in [-1000, 1000]
- The graph has no negative cycle, so every shortest path is shorter than `V` edges and `|D[i][j]| ≤ 2,047,000` when it exists
- Performance is measured with V = 1,500 (negative weights) and V = 2,048 (sparse random graph)
