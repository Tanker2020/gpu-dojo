Write a program for the **router** of a Mixture-of-Experts (MoE) layer. Each token has a vector of `E` router logits, one per expert. The router turns them into probabilities with a softmax, keeps the `k` most probable experts (the token will be processed by those experts only), and renormalizes the kept probabilities so that they sum to 1; those are the weights used to mix the experts' outputs.

`logits` is a `T × E` matrix (row-major, token `t` at `logits[t·E ...]`). For every token:

1. `p = softmax(logits[t])`.
2. Choose the `k` experts with the largest `p` (equivalently, the largest logits), in **descending** order. **Ties go to the lower expert index**: if two logits are equal, the one with the smaller index comes first, and when equal logits straddle the `k`-th place the lower index is kept.
3. `indices[t·k + i]` is the `i`-th chosen expert; `weights[t·k + i] = p[chosen_i] / Σ_{j<k} p[chosen_j]`.

`indices` is compared exactly. `weights` is compared with `atol = 1e-6`, `rtol = 1e-5` against a double-precision reference. The softmax denominator over all experts cancels in the renormalization, so the weights equal a softmax over the `k` selected logits.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `logits`, `indices`, `weights` do not alias. All device pointers are at least 16-byte aligned. Logits are finite.
- Logits can be as large as ±1000: a softmax that does not subtract the maximum overflows.

## Constraints
- 1 ≤ T ≤ 4,194,304; 1 ≤ E ≤ 512; 1 ≤ k ≤ min(E, 8); T · E ≤ 100,000,000
- -1000.0 ≤ logits ≤ 1000.0
- Performance is measured with (T, E, k) = (1048576, 64, 2) and (262144, 256, 8)
