Write a program that unpacks 4-bit quantized weights into floats, the first step of every "weight-only int4" LLM inference kernel.

The `N` weights are stored two per byte in `packed` (`(N + 1) / 2` bytes). Element `i` is in byte `i / 2`: the **low nibble** (`byte & 15`) when `i` is even and the **high nibble** (`byte >> 4`) when `i` is odd. A nibble is an **unsigned** number 0..15 stored with a **zero point of 8**, so the integer weight is `nibble - 8` (range −8..+7). If `N` is odd, the high nibble of the last byte is unused padding and may hold anything.

Weights are scaled in groups of `G` consecutive elements: `scales` has `(N + G - 1) / G` floats and group `g` covers elements `g·G … g·G + G − 1` (the last group may be shorter). `G` is any positive integer, not necessarily a multiple of 8 or even of 2. For every element:

`out[i] = (nibble(i) - 8) * scales[i / G]`

(integer division; one float multiplication, so the result is exact up to a relative tolerance of `1e-6`).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `packed`, `scales`, `out` never alias. All device pointers are at least 16-byte aligned.
- Keep indices that multiply by 2 or 8 in 64-bit arithmetic if you use them for `N` close to the limit (`N` itself fits in an `int`).

## Constraints
- 1 ≤ N ≤ 100,000,000; 1 ≤ G ≤ 1,000,000,000
- Performance is measured with N = 67,108,864 (G = 128) and N = 50,000,001 (G = 32)
