Write a program that finds, for each of `Q` query points, the **nearest data point** among `P` points in `D` dimensions, using the squared Euclidean distance.

`points` is `P × D` and `queries` is `Q × D`, both row-major floats (point `p`, coordinate `k` is `points[p * D + k]`). For query `q` write to `nearest[q]` the index `p` that minimises `sum over k of (points[p][k] − queries[q][k])²`. **Ties are broken by the lowest index**: if several points have the same smallest distance, report the smallest `p`.

All coordinates are **integers** (stored as floats) with magnitude at most 255, and `D ≤ 32`, so every squared distance is an integer below `2²⁴` and is computed exactly in float in any order: the result is unambiguous and is compared exactly. (With arbitrary floats near-ties would make the answer depend on rounding; this problem avoids that on purpose.)

Nearest-neighbour search is the core of k-NN classifiers, k-means assignment and retrieval. The brute-force version compares every query with every point, `P · Q · D` work, and is the baseline that spatial indexes try to beat. It is compute-bound for large `P · Q` and a parallelism problem when there are few queries.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `nearest` holds `Q` ints and is uninitialized when `solve` is called; `points` and `queries` must not be modified.
- On equal distances return the smallest point index.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ P ≤ 5,000,000; 1 ≤ Q ≤ 100,000; 1 ≤ D ≤ 32; P · Q ≤ 4,300,000,000
- Coordinates are integers in [-255, 255]
- Performance is measured with Q = 16,384, P = 262,144, D = 8 and with Q = 64, P = 4,000,000, D = 3
