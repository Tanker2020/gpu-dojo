Write a program that finds the **connected components** of an undirected graph.

The graph has `V` vertices numbered `0 .. V-1` and `E` edges, given as two arrays `eu` and `ev` of length `E`: edge `e` joins vertices `eu[e]` and `ev[e]`. Edges are undirected (an edge can be used in both directions), so `(u, v)` and `(v, u)` are the same edge. Two vertices are in the same **component** if there is a path between them. The edge list can contain **self-loops** (`eu[e] == ev[e]`) and **duplicate edges** (the same pair several times, in either orientation); vertices that appear in no edge are components of their own; `E` can be 0.

Write to `labels[v]` a **component label** for every vertex such that two vertices have the same label **if and only if** they are in the same component. The label values do not matter: they can be any 32-bit integers (the smallest vertex number of the component is a natural choice, but `labels` can also be shuffled or offset). The judge checks that your labelling is a relabelling of the true partition, so it rejects both a **merged** answer (two components given one label) and a **split** answer (one component given two labels), and it tells you which two vertices disagree.

Connected components is the standard test of *irregular, data-dependent* parallelism. The simplest GPU algorithm, label propagation (every vertex adopts the smallest label of its neighbours, repeat until nothing changes), needs as many rounds as the diameter of the largest component: a road network or a path of 100,000 vertices takes 100,000 rounds and a kernel launch with a host round trip each. The fast algorithms use union-find trees or pointer jumping to make the number of rounds independent of the diameter.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `eu` and `ev` must not be modified. `labels` is uninitialized when `solve` is called: you must write all `V` entries. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.
- `E` can be 0, in which case `eu` and `ev` may point to empty arrays.
- Concurrent threads may link the same vertices at the same time and may repair each other's work; the result must not depend on who wins. A race that loses a link shows up as a split component, and one that creates a false link shows up as a merged one.

## Constraints
- 1 ≤ V ≤ 10,000,000; 0 ≤ E ≤ 40,000,000
- 0 ≤ eu[e], ev[e] < V
- Performance is measured on a random graph with V = 8,000,000 and E = 16,000,000, on a 2,048 × 2,048 grid (V = 4,194,304, E = 8,384,512, diameter 4,094), on the path 0 - 1 - ... - 29,999, and on a star with V = 4,000,000
