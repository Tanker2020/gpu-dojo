Write a program that runs **k-means clustering** (Lloyd's algorithm) for a fixed number of iterations on integer points.

There are `N` points in `D` dimensions (`points`, row-major: coordinate `j` of point `i` is `points[i*D + j]`) and `K` starting centroids (`centroids_init`, `K x D`). One iteration has two steps:

1. **Assign.** Each point goes to the cluster whose centroid is nearest in **squared Euclidean distance**, `Σ_j (points[i][j] − c[k][j])²`. **Ties** (two centroids at exactly the same distance) go to the **smallest cluster index**.
2. **Update.** Each centroid that received at least one point becomes the **mean** of its points: for every coordinate, the sum of that coordinate over the cluster divided by the cluster size, where the sum is a 64-bit integer and the division is the **C integer division (truncation toward zero, also for negative sums)**. A cluster that received **no points** (an *empty cluster*) **keeps its previous centroid unchanged**.

Repeat for `iters` iterations. Write the final centroids (`K x D`, after the last update) to `centroids`, and for every point the cluster it was assigned to **in the last iteration** (that is, with respect to the centroids as they were *before* the last update) to `labels`.

Everything is exact integer arithmetic, so every correct implementation produces **bit-identical** results and the output is compared exactly: there is no tolerance and no "near tie" ambiguity. This is deliberate: with floating-point distances and means, two correct implementations disagree on points that are almost equidistant, and the disagreement then spreads through the later iterations. (The price: distances must be computed exactly. They can reach about `1.3·10⁸`, which is beyond the 24 bits of precision of a `float`, and coordinate sums can exceed `2³¹`.)

K-means is a classic mix of a compute-heavy step (`N·K·D` multiply-adds per iteration) and an irregular reduction (a segmented sum whose segment is the label of the point).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `points` and `centroids_init` must not be modified. `labels` and `centroids` are uninitialized when `solve` is called; both must be fully written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- The number of iterations is exactly `iters` (not "until convergence"); stopping early because nothing changed is allowed only if the result is identical.

## Constraints
- 1 ≤ N ≤ 4,000,000; 1 ≤ K ≤ 128; 1 ≤ D ≤ 32; 1 ≤ iters ≤ 50
- every coordinate (of points and of initial centroids) is an integer in [−1000, 1000]
- Performance is measured with (N, K, D, iters) = (2,000,000, 64, 16, 10) and (1,000,000, 8, 4, 20)
