Write a program that applies the **SiLU activation** (also called Swish): `out[i] = x[i] * sigmoid(x[i])`, where `sigmoid(t) = 1 / (1 + e^(-t))`. Equivalently `out[i] = x[i] / (1 + e^(-x[i]))`.

SiLU is the activation inside the feed-forward blocks of most modern language models (as the gate of SwiGLU).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` is an input and must not be modified. Every element of `out` must be written.
- Inputs are finite and the output must be finite. The result is compared with a tolerance (absolute 1e-5 plus relative 1e-4).

## Constraints
- 1 ≤ N ≤ 100,000,000
- -100.0 ≤ x[i] ≤ 100.0
- Performance is measured with N = 25,000,000
