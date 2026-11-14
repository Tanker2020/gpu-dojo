## Overview
All-pairs shortest paths on a dense graph is the textbook case for Floyd-Warshall: three nested loops, no queue, no priority list, and exactly `V³` "relaxations" `D[i][j] = min(D[i][j], D[i][k] + D[k][j])`. The only rule is that the loop over the intermediate vertex `k` is the **outermost** one: after step `k`, `D[i][j]` is the best path from `i` to `j` that stops only at vertices `0 .. k`.

Two things make it a good GPU problem. First, inside one step `k` all `V²` updates are independent (in a graph without negative cycles, row `k` and column `k` do not change during step `k`, because `D[k][k] = 0`), but the `V` steps are strictly ordered. A one-kernel-per-`k` implementation is easy and it is also memory-bound: it streams the whole matrix `V` times. Second, the relaxation `min(old, a + b)` is a matrix multiplication in the (min, +) semiring ("add" replaces "multiply" and "min" replaces "sum"). Everything you know from [Puzzle 16](#/puzzles/p16_matmul_tiled) about reusing tiles in shared memory carries over, with one wrinkle: the matrix you read and the matrix you update are the same matrix, so the tiles must be processed in a dependency order. That order is the **blocked Floyd-Warshall** algorithm.

**The INF convention** needs care. `INF = 1,000,000,000` means "no edge" and must also be the answer for "no path". With negative weights, `INF + (-5)` is smaller than `INF`, so an unguarded relaxation turns a missing path into a path of length `INF - 5`. Two clean solutions: skip the update when either operand is INF (a branch or a select), or let the false values live (any false value stays above `INF / 2`, because real path lengths are at most 2,047,000 in absolute value) and reset everything `>= INF / 2` to `INF` in a final pass. `INF + INF = 2e9` fits in a 32-bit `int`, so the second option needs no care about overflow, but only because INF is a billion and not `INT_MAX`.

## Approach 1: one kernel per pivot `k`
### Intuition
Launch `V` kernels. Kernel `k` has one thread per `(i, j)` and does exactly the textbook update; rows of threads read `D[i][k]` (one value per row) and `D[k][j]` (one row, shared by everybody). The update writes only if the new value is smaller, so row `k` and column `k` are never written and the kernel has no race.

### Implementation
```include cuda/naive.cu
```

### Complexity
`V³` relaxations and `V` launches. Each launch reads and writes a `V × V` matrix (16 MB for `V = 2,048`), which fits in this GPU's 48 MB L2 cache, so the traffic comes from L2 and not from DRAM, but it is still `V` full sweeps: about 0.27 TFLOP/s of relaxations (8.6 billion in 31 ms for `V = 2,048`). Per relaxation the kernel does three loads and a compare for one add, so it is bound by load/store throughput, not by integer arithmetic.

## Approach 2: blocked, 32 x 32 tiles, one thread per element
### Intuition
Cut `D` into `T × T` tiles (`nb = ceil(V / T)` tiles per side). Round `r` handles the pivots `k` of tile index `r` (the `T` values `r*T .. r*T+T-1`) in three phases:
1. **Phase 1**: tile `(r, r)` is processed alone with all its `T` pivots, entirely in shared memory.
2. **Phase 2**: every other tile in tile-row `r` (`D[r][c]`) and tile-column `r` (`D[c][r]`) is updated with the same pivots, using the finished diagonal tile as the other operand.
3. **Phase 3**: every remaining tile `(i, j)` is updated from the finished tiles `(i, r)` and `(r, j)`: `D[i][j] = min(D[i][j], min over k of D[i][r*T+k] + D[r*T+k][j])`. This is a (min, +) matrix product of two tiles and it is where nearly all the work is: `(nb - 1)²` of the `nb²` tiles.

The phases are three kernels because each needs the previous one to be completely finished (a grid-wide dependency). Within a round the order is not a detail: phase 3 must see the *final* row and column panels, and phase 2 must see the *final* diagonal tile.

### Implementation
```include cuda/alt_tile32.cu
```

### Complexity
Still `V³` relaxations, but global traffic drops from `V` sweeps of the matrix to `nb` rounds that touch each tile a few times: about `3 * nb` launches instead of `V`. In phase 3 each add+min needs two reads from shared memory (`As[i][k]` and `Bs[k][j]`), so the shared-memory pipe is the limit: 6.8 ms for `V = 2,048` (1.3 TFLOP/s of relaxations), against 31 ms.

## Approach 3: blocked, 64 x 64 tiles, 4 x 4 per thread
### Intuition
The same algorithm with the register blocking of a fast GEMM. A block of 16 x 16 threads handles a 64 x 64 tile and each thread keeps a **4 x 4 patch of the output tile in registers**. For every pivot `k` it reads 4 values of the row panel (`As`) and 4 of the column panel (`Bs`) from shared memory and does 16 add+min pairs, so the shared-memory traffic per relaxation drops from 2 reads to 0.5. Edge tiles (when `V` is not a multiple of 64) are padded with `INF` while loading and masked when storing. The relaxation is branch free, `min(cur, a + b)`, and a final kernel resets entries `>= INF / 2` to `INF`.

Phases 1 and 2 are not on the critical path (`nb` and `2 * nb` blocks per round against `nb²` in phase 3), so they keep the simple one-element-per-thread-group structure. One subtlety they share: writes in the pivot loop are conditional (`if (v < s[i][j]) s[i][j] = v`), because the elements of row `k` and column `k` are *read* by every thread in step `k` and can never improve (`D[k][k] = 0`). Writing back an unchanged value would be a harmless write of the same number, but it is still a read/write conflict on one shared-memory word in the same barrier interval, which `compute-sanitizer --tool racecheck` reports. The conditional write is also what makes the "row `k` does not change in step `k`" claim visible in the code.

### Implementation
```include cuda/solution.cu
```

### Complexity
`V³` relaxations, `3 * ceil(V / 64)` kernel launches (96 for `V = 2,048`) plus one copy and one clean-up kernel. 3.8 ms for `V = 2,048`, about 2.3 TFLOP/s of relaxations (each is an add and a min, so 4.4 Tops/s of integer instructions, roughly a fifth of the peak of this GPU's integer pipes). About 8x faster than the pivot-per-kernel version. Going further (a larger patch per thread, interleaving the phases of different rounds, 8 x 8 patches) can buy more but not an order of magnitude.

## Performance on your GPU
```perf-table
```
The memory column (`GB/s`) is not meaningful here (it counts one read and one write of the matrix); look at GFLOP/s, which counts one relaxation as one operation. The ordering is the point: the textbook loop loses a factor of 5.5 to 8 to tiling because every pivot re-sweeps the matrix; the one-element-per-thread tile version is limited by shared-memory reads; register blocking removes much of that limit (1.8x).

## Common mistakes
- **No `INF` handling** (plain `min(D[i][j], D[i][k] + D[k][j])` and no final reset, or an INF check on only one operand): Wrong Answer on Example 2 (1 of 22 tests pass): vertex 1 cannot reach vertex 2, which has an edge of weight -1, and `INF - 1` appears in the output. This is the most common bug for this problem.
- **INF = INT_MAX** (a solution that uses `2147483647` as its own infinity): `INF + INF` wraps around to a negative number, which `min` happily chooses. Wrong Answer on the first test (0 of 22 pass; the output does not even match the convention of the statement).
- **Wrong order of the phases** in blocked Floyd-Warshall (phase 3 before phase 2): Wrong Answer, and only on graphs whose shortest paths pass through several tiles in a scrambled order. The path along a random permutation of the vertices fails (12 of 22 pass) while random sparse graphs pass, which is why that test exists. Skipping phase 2 entirely: Wrong Answer at `V = 65`, the first test with a second tile (8 of 22 pass).
- **Off-by-one in the pivot loop** of the diagonal tile (`k < T - 1`), or running too few rounds: Wrong Answer from the first test with a full tile (7 of 22 pass). Swapping the roles of the row panel and the column panel in phase 2, or reading the transposed element in phase 3: Wrong Answer at `V = 65` (8 of 22).
- **No bounds checks on partial tiles** when `V` is not a multiple of the tile size: here the out-of-range reads stay inside the allocation of the matrix (they read the next row), so the result is simply wrong (Wrong Answer at `V = 65`), not a Memory Error.
- **Forgetting `__syncthreads()` between pivots** in phase 1: threads run ahead and combine stale values (Wrong Answer on the first single-tile test), and `compute-sanitizer --tool racecheck` would report the hazard. **The loop over `k` inside**, i.e. an `(i, j, k)` order instead of `(k, i, j)`, computes only paths of at most two edges: Wrong Answer on Example 1.
- Not copying `W` into `D` before the in-place updates: `D` is uninitialized, so Wrong Answer immediately.

## Going further
- A dense graph is the natural case for Floyd-Warshall. For a sparse graph with non-negative weights, running a single-source algorithm (Dijkstra, delta-stepping) from every source is much cheaper; with negative edges, **Johnson's algorithm** re-weights the graph with one Bellman-Ford pass (the same potential trick the test generator uses to create negative edges that cannot form a negative cycle) and then runs the non-negative algorithm.
- Repeated squaring of the (min, +) matrix computes shortest paths with `log V` products instead of `V` steps, but each product is `V³`, so it does `log V` times more work; it only pays off when you have hardware that is much better at matrix products than at dependent steps.
- Real implementations: the blocked algorithm above is the Venkataraman et al. formulation and the basis of the GPU versions in cuGraph and Gunrock-style libraries; the tile sizes are chosen the way GEMM tile sizes are. See also [GEMM](#/arena/gemm), whose register blocking you reuse here, and [Breadth-First Search](#/arena/bfs) for the sparse, level-synchronous alternative when the graph has few edges and unit weights.
