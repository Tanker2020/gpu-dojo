## Overview
Weight-only int4 quantization stores LLM weights in 4 bits plus one float scale per group of (typically 128) weights, so that a 7-billion-parameter model fits in 4 GB. Before the weights can be used by an ordinary kernel they are unpacked to floats: this problem is that unpack step. Per element it is trivial (a shift, a mask, a subtraction, one multiply), so the kernel is **memory-bound with an unusual ratio**: it reads half a byte and writes four bytes per element. The output is eight times larger than the input, so the **stores** dominate the traffic, and the question is how efficiently they are issued.

Be careful with the format: two values per byte (low nibble first), an unsigned nibble with a **zero point of 8** (the weight is `nibble − 8`, not a sign-extended 4-bit number), and a scale index computed from the **element** index (`i / G`), where `G` may be any positive integer.

Relevant earlier puzzles: [2 (zip)](#/puzzles/p02_zip) and [6 (blocks)](#/puzzles/p06_blocks).

## Approach 1: one thread per scale group
### Intuition
The scale is shared by `G` elements, so load it once: a thread takes a group, fetches its scale and walks the `G` elements of the group serially.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N)` work, `4.5` bytes of traffic per element at best, but the threads of a warp write addresses `G` floats apart (512 bytes for `G = 128`), so none of the stores is coalesced, and with `G = 128` there are only `N/128` threads (524,288) in total. It is `6.2` times slower than the solution on `G = 128` and `5.0` times on `G = 32`.

## Approach 2: one thread per element
### Intuition
The textbook GPU mapping: consecutive threads handle consecutive outputs, so every store is coalesced; each thread reads its byte and its scale.

### Implementation
```include cuda/alt_thread_per_element.cu
```

### Complexity
`O(N)` work. Every packed byte is read by two threads and every scale by up to `G` threads, but all of that is served from the cache (a byte is read once from DRAM). On this GPU it is only 9% slower than the solution (0.556 ms against 0.515 ms), so it would also earn a gold medal. Nothing is wrong with it; the solution simply issues fewer, wider instructions.

## Approach 3: eight elements per thread, 32-bit loads and `float4` stores (the solution)
### Intuition
A 32-bit word of `packed` holds exactly 8 weights, and 8 floats are 32 aligned bytes. One thread loads the word, decodes the 8 nibbles with shifts, multiplies by the scale and issues two `float4` stores. When all 8 elements fall into one group (always the case when `G` is a multiple of 8) the scale is loaded once, otherwise each element looks up its own group. The final partial word is handled element by element.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N)` work, `4.5` bytes per element, with 16-byte stores and 4-byte loads, i.e. 8 times fewer memory instructions than the per-element kernel.

## Performance on your GPU
```perf-table
```
`N = 67,108,864, G = 128`: the solution takes 0.515 ms (590 GB/s counted at 4.5 bytes plus scales per element, 88% of peak); the per-element kernel 0.556 ms; the per-group kernel 3.15 ms. `N = 50,000,001, G = 32` (odd length, shorter groups): 0.389 ms, 0.420 ms and 1.93 ms. The vector loads buy a little; the coalesced stores buy the factor 5 to 6.

## Common mistakes
- **Sign-extending the nibble** (treating 0xF as −1 instead of 15 − 8 = 7): *Wrong Answer*, the first example.
- **Swapped nibble order** (high nibble first): *Wrong Answer*, the first example.
- **Indexing the scales with the byte index** (`(i / 2) / G`): *Wrong Answer* as soon as a group boundary is crossed (the first example).
- **One scale per word of 8** (assuming `G` is a multiple of 8): *Wrong Answer* for `G = 3, 5, 7`, which the tests contain.
- **Dropping or mis-scaling the tail** when `N` is not a multiple of 8: *Wrong Answer* (the last elements stay at the harness's fill pattern).
- **Writing past the end** (no `i < N` guard, or a tail loop up to the end of the word): *Wrong Answer*, reported by the out-of-bounds canary.
- **A thread-per-group kernel that forgets the last group is shorter**: writes past `out`, caught by the same canary.

## Going further
Real kernels (GPTQ, AWQ, Marlin) rarely materialize the floats: they dequantize inside the matrix-multiply kernel, in registers, right before the tensor-core instruction, so the 8× expansion never touches DRAM. The unpacking itself uses tricks like `lop3` and `prmt` to convert several nibbles per instruction. Related: [Per-Row INT8 Quantization](#/arena/quantize-int8) (the opposite direction), [Embedding Lookup](#/arena/embedding-lookup).
