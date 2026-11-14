Write a program that computes a **1D convolution in "valid" mode**. Given a signal `input` of `N` floats and a filter `kernel` of `K` floats (`K ≤ N`), produce the `N - K + 1` outputs

`out[i] = sum over j = 0..K-1 of input[i + j] * kernel[j]`

Only positions where the filter lies entirely inside the signal are computed (no padding). As in deep-learning libraries, the filter is **not flipped** (technically a cross-correlation). Convolution is the building block of CNNs, filters and audio processing, and the first problem with real *data reuse*: each input element is read by up to `K` outputs. The result is compared with a tolerance (absolute 1e-3 plus relative 1e-4).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `input` and `kernel` must not be modified. Every element of `out` (`N - K + 1` floats) must be written.
## Constraints
- 1 ≤ K ≤ 2047
- K ≤ N ≤ 100,000,000
- -1.0 ≤ input[i], kernel[j] ≤ 1.0
- Performance is measured with N = 16,000,000 and K = 255
