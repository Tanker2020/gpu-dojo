Write a program that applies **rotary position embedding** (RoPE), the way most transformer language models inject token positions into queries and keys.

`x` holds `S` tokens, each with `NH` heads of `D` floats (`D` even), row-major: element `d` of head `h` of token `s` is at `x[(s·NH + h)·D + d]`. Token `s` sits at position `pos[s]` (the positions are an input; they need not be `0, 1, 2, ...`). With `half = D / 2`, every head vector is cut into the pairs `(d, d + half)` for `d` in `[0, half)`, and each pair is rotated by an angle that depends on the position and on `d` only:

`theta(s, d) = pos[s] · base^(−2d / D)`

`out[d] = x[d]·cos(theta) − x[d + half]·sin(theta)` and `out[d + half] = x[d + half]·cos(theta) + x[d]·sin(theta)`.

(This is the "rotate half" layout; the neighbouring-pair "interleaved" layout is a different convention and will fail the tests.) Results are compared with a double-precision reference with absolute tolerance `2e-3` and relative tolerance `1e-3`: angles up to a couple of thousand radians computed in float are only accurate to about `1e-4` radians anyway, which is what sets this tolerance (a tighter one would reject correct float code).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `S·NH·D` floats and is uninitialized when `solve` is called; `x` and `pos` must not be modified.
- `base` is a float scalar (10000.0 in the usual models).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ S ≤ 100,000, 1 ≤ NH ≤ 64, D even with 2 ≤ D ≤ 256, S · NH · D ≤ 70,000,000
- 0 ≤ pos[s] ≤ 2,047 (the angle then stays below about 2,100 radians)
- 1.0 < base ≤ 1,000,000.0; -5.0 ≤ x ≤ 5.0 (the angle is computed in float: its error, about 1e-4 radians at the largest positions, is multiplied by |x|)
- Performance is measured with S = 4096, NH = 32, D = 128 and with S = 65536, NH = 8, D = 64
