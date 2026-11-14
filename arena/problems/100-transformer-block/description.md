This is the capstone: implement **one pre-norm transformer decoder block** on a sequence of `S` tokens, from `LayerNorm` to the second residual. It is built entirely from pieces that appear earlier in the bank ([LayerNorm](#/arena/layer-norm), [GEMM](#/arena/gemm), [Causal Attention](#/arena/causal-attention) and [Multi-Head Attention](#/arena/multi-head-attention), [GELU](#/arena/gelu), [Flash Attention](#/arena/flash-attention)), and every stage of the block is visible in the output.

All arrays are `float`, row-major. `x` and `out` are `S × D` (`D` is the model width). The weight matrices are stored **(input, output)**: `Wq`, `Wk`, `Wv`, `Wo` are `D × D`, `W1` is `D × F`, `W2` is `F × D`, and a product `y = h · W` means `y[i][o] = Σ_c h[i][c] · W[c·ncols + o]`. There are `H` heads of width `dh = D / H`; head `hd` uses the columns `hd·dh .. hd·dh + dh - 1` of `q`, `k` and `v`. There are no biases in the linear layers.

The block, in this order:

1. `h1 = LayerNorm(x) ⊙ ln1_g + ln1_b`, where for every row `mean = (1/D) Σ x`, `var = (1/D) Σ (x − mean)²` (biased), and `LayerNorm(x) = (x − mean) / sqrt(var + 1e-5)`.
2. `q = h1·Wq`, `k = h1·Wk`, `v = h1·Wv`.
3. **Causal multi-head attention**: for head `hd` and token `i`, `a[i] = Σ_{j ≤ i} softmax_j(q_i · k_j / sqrt(dh)) · v_j`, the softmax taken over the visible keys `j ≤ i` only (the token itself included), the dot products over the `dh` columns of the head. The heads are concatenated back into an `S × D` matrix `a`.
4. `x2 = x + a·Wo` (**residual** around the attention, from the block input `x`).
5. `h2 = LayerNorm(x2) ⊙ ln2_g + ln2_b` (same epsilon).
6. `out = x2 + gelu(h2·W1)·W2`, with the tanh approximation `gelu(u) = 0.5 · u · (1 + tanh( sqrt(2/π) · (u + 0.044715 · u³) ))` (**residual** around the MLP, from `x2`).

The result is compared with a double-precision reference with an absolute tolerance of `1e-4` plus a relative tolerance of `1e-4` per element. The tolerance was chosen by measurement: the two float implementations in this bank (a register-blocked SGEMM with fused attention, and plain tiles with a materialized attention matrix) pass at `5e-5` on every test, and the first one fails at `2e-5`, so the largest float error is between `2e-5` and `5e-5` and `1e-4` leaves a factor of two to five; it is tight enough that dropping or changing any single stage fails (a residual, a LayerNorm, the causal mask, the `1/sqrt(dh)` scale, the GELU or its tanh form, the order of the weights), which is checked in the editorial.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels, the launch configuration and the intermediate layouts.
- `solve` has C++ linkage. External libraries (cuBLAS, cuDNN, CUB, Thrust, ...) are not allowed.
- All inputs must not be modified; `out` is uninitialized on entry and must be completely written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- The two `LayerNorm` epsilons are the constant `1e-5`; they are not parameters.

## Constraints
- 1 ≤ S ≤ 4,096; 1 ≤ D ≤ 512; 1 ≤ H ≤ D with H dividing D and D / H ≤ 64; 1 ≤ F ≤ 2,048
- H · S² ≤ 100,000,000 (so that an implementation that materializes the score matrices still fits in memory)
- Inputs are moderate: |x| ≤ 100 in the tests, weights of order `1/sqrt(fan_in)`, LayerNorm scales near 1
- Performance is measured with (S, D, H, F) = (2,048, 512, 8, 2,048), (4,096, 256, 4, 1,024) and (1,024, 512, 8, 1,024)
