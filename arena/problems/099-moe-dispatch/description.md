Write the **dispatch step of a Mixture-of-Experts layer**. A router has assigned each of `T` tokens to one of `E` experts. Before the experts can run (each on a contiguous batch of rows, for example with a grouped matrix multiplication), the tokens must be **grouped by expert**.

Inputs: `x`, `T` token vectors of `H` floats (row `i` is `x[i*H .. i*H+H-1]`), and `expert[i] ∈ [0, E)` for each token. Compute:

- `offsets` (`E + 1` ints): `offsets[e]` is the number of tokens whose expert is **smaller than `e`**, so `offsets[0] = 0` and `offsets[E] = T`. Expert `e` owns the slots `offsets[e] .. offsets[e+1]-1` (an expert with no tokens has `offsets[e] == offsets[e+1]`).
- `src` (`T` ints): `src[slot]` is the original index of the token placed at position `slot`.
- `y` (`T × H` floats): row `slot` of `y` is row `src[slot]` of `x`.

The grouping is **stable**: the slots of expert `e` are filled with its tokens in their **original order** (increasing token index). In other words the slot of token `i` is `offsets[expert[i]] + (the number of tokens j < i with expert[j] == expert[i])`. The result is unique, so it is checked **exactly** (rows are copied, not recomputed). Stability is the point of the problem: a parallel program that hands out slots with an atomic counter per expert gets a valid *grouping* in a nondeterministic order, which is rejected here (the order of tokens inside an expert decides, for instance, which rows are dropped when an expert has a capacity limit, and downstream results must be reproducible).

Cases the tests cover: experts with zero tokens, all tokens routed to one expert (including the last one), a single expert (`E = 1`), `E` as large as 1,024, token counts that are not multiples of anything, tokens already sorted or reverse sorted by expert, and heavily skewed distributions.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` and `expert` must not be modified; `y`, `src` and `offsets` are uninitialized on entry and must be completely written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.

## Constraints
- 1 ≤ T ≤ 4,000,000; 1 ≤ H ≤ 1,024; 1 ≤ E ≤ 1,024; T · H ≤ 130,000,000
- 0 ≤ expert[i] < E
- Performance is measured with (T, H, E) = (1,000,000, 64, 64), (2,000,000, 32, 8, about half of the tokens on expert 0) and (500,000, 128, 1,024)
