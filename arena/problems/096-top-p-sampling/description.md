Write the sampling step of an LLM decoder: **top-p (nucleus) sampling**. For every one of `B` rows you are given `V` non-negative weights (one per vocabulary token) and one uniform random number `u`, and you must return the index of the sampled token.

The rule, for one row, with the weights `w[0..V-1]`:

1. **Order** the tokens by weight **descending**; tokens with equal weights are ordered by **index ascending**. Let `c_k` be the sum of the first `k + 1` weights in this order (`c_0` is the largest weight).
2. The **nucleus** is the shortest prefix whose mass reaches `p` of the total: `n` is the smallest count with `c_{n-1} ≥ p · S`, where `S` is the row total (so `n ≥ 1`: the top token is always in; the token that crosses the threshold is included). Its mass is `Nm = c_{n-1}`.
3. **Sample** inside the nucleus: the answer is the token at the first position `k < n` with `c_k > u · Nm` (**strictly greater**). Equivalently, tokens occupy the half-open intervals `[c_{k-1}, c_k)` of `[0, Nm)` and `u · Nm` selects one of them.

Example: weights `[0, 4, 2, 2, 1, 1]`, `p = 0.75`, `u = 0.5`. Sorted order: token 1 (4), token 2 (2), token 3 (2), token 4 (1), token 5 (1), token 0 (0); `c = 4, 6, 8, 9, 10, 10`; `p · S = 7.5`, so `n = 3` and `Nm = 8`; `u · Nm = 4`; `c_0 = 4` is not `> 4`, `c_1 = 6` is, so the result is token **2** (the tie between tokens 2 and 3 goes to the lower index).

**The inputs are chosen so that the rule is exact and the answer does not depend on how you add things up.** The weights `w` are non-negative **integers** stored as `float`, every row has total `1 ≤ S ≤ 65,536`, and `p` and every `u` are multiples of `1/256` (`u ∈ {0, 1/256, ..., 255/256}`, `p ∈ {0, 1/256, ..., 1}`). All cumulative sums are integers below `2^24`, and `p · S` and `u · Nm` are an integer times `k/256` with `k ≤ 256`, so they are exact in `float` as well as in `double`: a correct implementation cannot be rejected because of rounding or summation order, and the comparisons `≥` and `>` above are decided exactly even when a cumulative sum lands exactly on a threshold (the tests do this on purpose). If you prefer, work in integers: `c_k ≥ p · S` ⟺ `c_k ≥ ceil(p · S)`, and `c_k > u · Nm` ⟺ `c_k ≥ floor(u · Nm) + 1`.

Rows differ a lot: the usual shape is a few heavy tokens and a long tail (here the tail is made of ties at small integer weights), but a row can also be flat, consist of a single non-zero token, or have every token tied. Weights may be 0; a token with weight 0 is never sampled (its interval is empty).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration. `tok` must contain, for every row `b`, the index (0 to `V - 1`) of the token chosen by the rule above with `u = u[b]`; it is checked exactly.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `w` and `u` must not be modified. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- The weights are integer-valued floats. Reading them as `int` (`(int)w[i]`) is exact.

## Constraints
- 1 ≤ B ≤ 4,096; 1 ≤ V ≤ 131,072; B · V ≤ 40,000,000
- Every weight is an integer with 0 ≤ w ≤ 65,536 and every row total is between 1 and 65,536
- `p` is a multiple of 1/256 in [0, 1]; every `u` is a multiple of 1/256 in [0, 1)
- Performance is measured with (B, V) = (256, 131,072), (1,024, 32,768) and (4,096, 8,192)
