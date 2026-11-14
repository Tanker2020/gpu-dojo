Write a program that applies **group normalization** to a batch of feature maps. The `C` channels of each sample are split into `G` groups of `C / G` consecutive channels, and every group is normalized to zero mean and unit variance over *all* of its elements (its channels and its `S` spatial positions). It is the normalization used in diffusion models and detection networks, where batch statistics are unreliable: `G = 1` gives layer norm over the whole sample and `G = C` gives instance norm.

`x` and `y` are `N × C × S` arrays (element `(n, c, s)` at `[(n·C + c)·S + s]`; `S` is the flattened spatial size `H·W`). `gamma` and `beta` have `C` entries (one per channel). For sample `n` and group `g`, let `Cg = C / G` and let `X` be the `Cg·S` contiguous elements of channels `g·Cg … g·Cg + Cg − 1`. With the **biased** variance:

`mean = (1/|X|) Σ x`, `var = (1/|X|) Σ (x − mean)²`
`y = (x − mean) / √(var + eps) · gamma[c] + beta[c]`    (`c` = the channel of the element)

The reference accumulates in double precision (`atol = rtol = 2e-4`), so a float implementation must compute the variance carefully.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x`, `gamma`, `beta` and `y` do not alias. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- `G` divides `C`. A group may contain a single element (then `var = 0` and `y = beta[c]`).

## Constraints
- 1 ≤ N, 1 ≤ C, 1 ≤ S, 1 ≤ G ≤ C, G divides C; N · C · S ≤ 100,000,000; (C / G) · S ≤ 4,194,304
- 0 ≤ eps ≤ 1 (eps = 0 only when every group has a non-zero variance)
- Values have magnitude up to 1,000 (with a standard deviation of at least 0.3 inside a group, except for constant groups)
- Performance is measured with (N, C, S, G) = (32, 128, 4096, 32) and (64, 256, 1023, 32)
