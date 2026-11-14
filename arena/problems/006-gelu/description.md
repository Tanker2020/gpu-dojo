Write a program that applies the **GELU activation** (Gaussian Error Linear Unit), using the widely used tanh approximation. Given `N` floats `x`, compute for every `0 ≤ i < N`:

`out[i] = 0.5 * x * (1 + tanh( sqrt(2/π) * (x + 0.044715 * x³) ))`

with `sqrt(2/π) = 0.7978845608`. GELU is the activation of BERT, GPT-2 and many other transformers.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- Use exactly the tanh approximation above (not the exact `erf` form). The result is compared with a tolerance (absolute 1e-5 plus relative 1e-4).

## Constraints
- 1 ≤ N ≤ 100,000,000
- -100.0 ≤ x[i] ≤ 100.0
- Performance is measured with N = 25,000,000
