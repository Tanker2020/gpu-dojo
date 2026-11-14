Write a program that performs an **embedding lookup**: given `T` token ids and an embedding table with `V` rows of `D` floats, copy row `ids[t]` of the table into row `t` of the output.

`table` is `V × D` row-major (row `v` starts at `table[v * D]`), `ids` has `T` entries and `out` is `T × D` row-major: `out[t * D + d] = table[ids[t] * D + d]`. A **negative id** denotes a padding token: its output row must be all zeros and the table must not be read for it. Ids are otherwise in `[0, V)`, and the same id may appear many times.

An embedding lookup is the first layer of every language model, and the archetype of a **gather**: the reads are scattered over a big table (rows are far apart), but each row is a long contiguous run, so the whole question is how the threads of a warp divide a row between them. The result is exact (it is a copy).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `T·D` floats and is uninitialized when `solve` is called; `ids` and `table` must not be modified.
- Padding ids (negative values) must produce zero rows. Valid ids are guaranteed to be below `V`.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (a row starts at a 16-byte boundary only when `D` is a multiple of 4).
## Constraints
- 1 ≤ T ≤ 2,000,000; 1 ≤ V ≤ 1,000,000; 1 ≤ D ≤ 4,096
- T · D ≤ 70,000,000 and V · D ≤ 70,000,000
- -1 ≤ ids[t] < V
- Performance is measured with T = 262,144, V = 200,000, D = 256 (a 205 MB table) and with T = 1,000,000, V = 400,000, D = 64
