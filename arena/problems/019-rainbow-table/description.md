Write a program that applies an iterated 32-bit hash to every element, the inner loop of a hash-chain / rainbow-table generator. For each `0 ≤ i < N`, start with `v = input[i]` and apply the round function `rounds` times: `v = H(v)`. Then `out[i] = v`.

`H` is **FNV-1a** over the 4 bytes of `v` (little-endian: least-significant byte first), with 32-bit unsigned wraparound:

```
h = 2166136261            // 0x811C9DC5
for k = 0..3:
    h = h XOR ((v >> (8*k)) & 0xFF)
    h = h * 16777619      // 0x01000193, mod 2^32
H(v) = h
```

With `rounds = 0` the output equals the input. All arithmetic is integer, so the result is compared **exactly**.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `input` is an input and must not be modified. Every element of `out` must be written.
- The work per element is large compared with its memory traffic: keep the chain state in a register.
## Constraints
- 1 ≤ N ≤ 100,000,000
- 0 ≤ rounds ≤ 4096
- 0 ≤ input[i] ≤ 4,294,967,295
- Performance is measured with N = 25,000,000 and rounds = 64
