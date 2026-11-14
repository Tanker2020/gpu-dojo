Implement **grouped-query attention** (GQA), the attention variant used by most recent language models. There are `Hq` query heads but only `Hkv` key/value heads, where `Hq` is a multiple of `Hkv`; let `g = Hq / Hkv` be the group size. Query head `h` uses key/value head `h / g` (integer division): heads `0 .. g−1` share kv head 0, heads `g .. 2g−1` share kv head 1, and so on. (`g = 1` is ordinary multi-head attention, `Hkv = 1` is multi-query attention.)

Shapes, all row-major: `Q` and `output` are `B × Hq × Sq × d`, `K` and `V` are `B × Hkv × Skv × d`. So element `(b, h, i, c)` of `Q` is at `((b·Hq + h)·Sq + i)·d + c`, and element `(b, k, j, c)` of `K` is at `((b·Hkv + k)·Skv + j)·d + c`.

There are `Sq ≤ Skv` queries per head and `Skv` keys per kv head; the queries are the **last** `Sq` positions of the sequence (the keys before them are the cache). The mask is causal in absolute positions: query `i` sits at position `Skv − Sq + i` and sees the keys `0 .. Skv − Sq + i`, itself included. With `Sq = Skv` that is the usual lower triangle; with `Sq = 1` (one decoding step) the query sees all `Skv` keys. For every `(b, h, i)`, with `k = h / g` and `n = Skv − Sq + i + 1`:

`output[b][h][i][:] = Σ_{j < n} w[j] · V[b][k][j][:]`, `w[j] = exp(s[j] − m) / Σ_{j' < n} exp(s[j'] − m)`, `s[j] = (Q[b][h][i] · K[b][k][j]) / √d`, `m = max_{j < n} s[j]`.

Scores can be large (the tests include magnitudes around 100), so the softmax must be numerically stable. Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.

## Constraints
- 1 ≤ B ≤ 64, 1 ≤ Hkv ≤ Hq ≤ 64, `Hq` is a multiple of `Hkv`, 1 ≤ Sq ≤ Skv ≤ 8,192, 1 ≤ d ≤ 128
- B · Hkv · Skv · d ≤ 134,217,728
- Performance is measured with (B, Hq, Hkv, Sq, Skv, d) = (2, 32, 8, 1024, 1024, 64) and (4, 32, 8, 1, 8192, 128)
