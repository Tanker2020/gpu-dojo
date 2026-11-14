Write a program that computes the **gravitational acceleration** of `N` bodies in 3D with direct summation. `pos` holds `N` bodies as `(x, y, z, m)` (position and mass) in row-major order: body `i` is `pos[4i..4i+3]`. For every body `i` compute

`acc[i] = sum over all j of m_j · (r_j − r_i) / (|r_j − r_i|² + eps²)^(3/2)`

(with `G = 1`). The sum runs over **all** `j` including `j = i`, whose term is exactly zero because `r_j − r_i = 0` (the softening length `eps > 0` keeps the denominator positive even when two bodies coincide). The result `acc` has `N` rows of three floats, `acc[3i..3i+2]`.

The O(N²) direct sum is the benchmark of GPU computing: no memory is needed beyond the body list, and the arithmetic per interaction (about 20 flops, one reciprocal square root) is large compared to the data it needs, so a good kernel is limited by the arithmetic units once the body data are reused from shared memory. Results are compared with a double-precision reference with absolute tolerance `1e-2` plus relative tolerance `2e-3`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `acc` holds `3·N` floats and is uninitialized when `solve` is called; `pos` must not be modified.
- `eps` is a float scalar with `eps > 0`. The `j = i` term is exactly 0 and needs no special case.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (so `float4` loads of a body are legal).
## Constraints
- 1 ≤ N ≤ 200,000
- -1.0 ≤ x, y, z ≤ 1.0 (in the clustered tests, within 0.1 of each other); 0.5 ≤ m ≤ 1.5
- 0.001 ≤ eps ≤ 4.0
- Performance is measured with N = 65,536 and with N = 16,384 clustered bodies
