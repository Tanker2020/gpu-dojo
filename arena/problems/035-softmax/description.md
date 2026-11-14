Write a program that computes the **softmax** of a vector of `N` 32-bit floats:

`output[i] = exp(input[i] − M) / S`, where `M = max over j of input[j]` and `S = sum over j of exp(input[j] − M)`.

Subtracting the maximum does not change the mathematical result (the factor `exp(−M)` cancels), but it keeps every exponent ≤ 0, so `exp` never overflows. The tests contain inputs near ±1000, where the naive formula `exp(x) / sum(exp(x))` produces `inf / inf = NaN`.

The vector is large (up to tens of millions of elements), so the maximum and the sum have to be computed with a *multi-block* reduction, and only then can the outputs be written. The outputs are compared with `|got − expected| ≤ 1e-10 + 2e-4 · |expected|`, so `expf` and `__expf` are both accepted but any approach that mishandles large magnitudes is not.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine.
- All device pointers are at least 16-byte aligned (so `float4` loads and stores are safe).
## Constraints
- 1 ≤ N ≤ 20,000,000
- -1000.0 ≤ input[i] ≤ 1000.0
- Performance is measured with N = 20,000,000
