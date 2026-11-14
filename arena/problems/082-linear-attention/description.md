Implement **causal linear attention**. Softmax attention costs `O(S²)` per head because every query is compared with every key. Linear attention replaces `exp(q · k)` by a product of *feature maps*, `φ(q) · φ(k)`, with the non-negative map

`φ(x) = x + 1` if `x > 0`, `φ(x) = exp(x)` if `x ≤ 0` (that is `elu(x) + 1`, applied element by element to the `d` entries of a query or key vector).

There are `H` independent heads. `Q`, `K`, `V` and `output` are `H × S × d` row-major, so element `(h, i, c)` is at `(h·S + i)·d + c`. For head `h` and position `i` (positions are causal: token `i` sees the tokens `0..i`, itself included):

`output[h][i][:] = Σ_{j ≤ i} (φ(Q[h][i]) · φ(K[h][j])) · V[h][j][:]  /  ( Σ_{j ≤ i} φ(Q[h][i]) · φ(K[h][j]) + ε )`, with `ε = 10⁻⁶`.

The map `φ` is applied to `Q` and `K` only, never to `V`. Because `φ > 0` there is no overflow issue and no maximum to subtract. Evaluating the formula literally takes `O(S² d)` time and, if the `S × S` weights are stored, `O(S²)` memory; the problem is designed for an algorithm that takes `O(S d²)` time and `O(S d)` memory. For the largest tests (`S = 32,768`) an `S × S` matrix per head is not an option.

Results are compared with `|output − expected| ≤ 1e-4 + 1e-3 · |expected|`; the expected values come from a double-precision CPU reference (small tests) or from the reference GPU solution (the large tests). The inputs `V` have mean 1 so that the outputs are not all close to zero.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuDNN, ...) are not allowed.
- `output` is *uninitialized*: every element must be written.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime.

## Constraints
- 1 ≤ H ≤ 64, 1 ≤ S ≤ 65,536, 1 ≤ d ≤ 64, H · S · d ≤ 134,217,728
- Performance is measured with (H, S, d) = (8, 32768, 64) and (64, 2048, 32)
