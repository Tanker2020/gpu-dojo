Write a program that computes, for `N` pairs of 3D points, the Euclidean distance between the two points of each pair. The points are stored **array-of-structures**: point `i` of `p` is the interleaved triple `(p[3i], p[3i+1], p[3i+2]) = (x, y, z)`, the same for `q`. Then

`out[i] = sqrt( (p_x - q_x)² + (p_y - q_y)² + (p_z - q_z)² )`  for the `i`-th points of `p` and `q`.

Interleaved layouts like this (xyz, rgb, ...) are everywhere in real data. The result is compared with a tolerance (absolute 1e-5 plus relative 1e-5).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `p` and `q` (each `3N` floats) must not be modified. Every element of `out` (`N` floats) must be written.
## Constraints
- 1 ≤ N ≤ 100,000,000 (so `3N` fits in an `int`)
- -100.0 ≤ coordinates ≤ 100.0
- Performance is measured with N = 16,000,000
