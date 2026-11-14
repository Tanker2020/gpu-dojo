## Overview
Rotary position embedding rotates pairs of coordinates of every query/key head vector by an angle proportional to the token's position. In the "rotate half" layout used here, coordinate `d` is paired with coordinate `d + D/2`, and the pair `d` is rotated by `theta = pos * base^(-2d/D)`: low `d` rotate fast, high `d` slowly, which gives the model a bank of "clocks" with geometrically spaced periods. Because dot products of rotated vectors depend only on the position difference, attention gets relative positions for free.

For the GPU this is an **elementwise, memory-bound** problem with a little trigonometry per pair:

- a pair is two loads, one rotation, two stores: 16 bytes of traffic for 6 flops;
- the angle depends on the token and on `d`, **not on the head**, so with `NH` heads the same `D/2` sines and cosines are needed `NH` times;
- the angle `pos * freq` is large (up to ~2000 radians here), so its float rounding matters: the output error is about `|x| * 1e-4`, which is why the tolerance is `2e-3` and the inputs are bounded by 5.

If you did [Puzzle 7](#/puzzles/p07_blocks_2d) the 2D indexing is familiar; the structure is that of [RMS Norm](#/arena/rms-norm) without the reduction. See also [Embedding Lookup](#/arena/embedding-lookup), which feeds this layer in a transformer.

## Approach 1: one thread per element
### Intuition
Give every output element a thread. The thread works out which pair it belongs to (`i = d mod half`), loads both members, recomputes `powf` and `sincosf`, and writes its own half of the rotated pair.

### Implementation
```include cuda/naive.cu
```

### Complexity
`S*NH*D` threads, each doing one `powf`, one `sincosf` and two loads; every pair is therefore handled twice, and the trigonometry runs `NH * 2` times more often than needed. Memory traffic is the unavoidable `8` bytes per element (the second load of each pair comes from L1).

## Approach 2: one thread per pair
### Intuition
Halve the work: thread `p` loads the two members of its pair, computes `powf`/`sincosf` once and writes both results.

### Implementation
```include cuda/alt_pair_per_thread.cu
```

### Complexity
Half the threads and half the trigonometry of approach 1; still recomputes the angle for every head. When the data comes from DRAM it is as fast as the best kernel (the trigonometry hides behind the memory traffic), but when the data is in the L2 cache the trigonometry is exposed and it is about twice as slow as approach 3 (see below).

## Approach 3: one block per token, a shared cos/sin table
### Intuition
Because the angle is independent of the head, the first `D/2` threads of the token's block compute the `D/2` cosines and sines **once** into shared memory; after a barrier all threads loop over the token's `NH * D/2` pairs and only look the values up. The trigonometry drops by a factor `NH`.

### Implementation
```include cuda/solution.cu
```

### Complexity
`S * D/2` sine/cosine evaluations instead of `S * NH * D/2`; same `8` bytes per element of traffic, the minimum. The table needs `D/2` entries (at most 128 here), so it always fits in shared memory.

## Performance on your GPU
```perf-table
```
The two big benchmarks are bandwidth-bound, so there the differences are small. 4096 tokens x 32 heads x 128: the shared-table solution takes 0.223 ms (601 GB/s), the per-pair kernel the same, the per-element kernel 0.252 ms (1.1 times slower). 65536 tokens x 8 heads x 64: 0.437 ms (615 GB/s, close to the ~672 GB/s DRAM peak) against 0.547 ms (1.25 times slower). The per-element version is slower because it issues twice as many loads and twice as many sincos+pow evaluations per pair (it handles each pair from both halves); the table buys nothing over the per-pair kernel when the memory system is the bottleneck.

The third benchmark (2048 tokens x 32 heads x 64) is only 32 MB, so it fits in the L2 cache and the kernels are no longer limited by DRAM. Now the math shows: the solution takes 0.015 ms (about 2.2 TB/s), the per-pair kernel 0.032 ms (2 times slower), the per-element kernel 0.058 ms (3.8 times slower, it stays at about 575 GB/s because it is limited by `powf` and `sincosf`, not by memory). This is the case where the table matters, for example when RoPE runs on a chunk of tokens that was just produced by the previous layer. The scored runtime is the geometric mean of the three benchmarks.

## Common mistakes
- **Interleaved pairing** (`(2i, 2i+1)` instead of `(i, i+D/2)`): a valid RoPE variant used by other models, but not this one. *Wrong Answer*.
- **Using the token index `s` instead of `pos[s]`**: the examples already use positions that are not `0, 1, 2`. *Wrong Answer*.
- **A wrong frequency exponent**: `-i/D` instead of `-2i/D`, or `2*i/D` evaluated in integer arithmetic (zero for every `i < D/2`). *Wrong Answer*.
- **A sign error in the rotation** (`a*c + b*s` for the first half): mixes a rotation with a reflection. *Wrong Answer*.
- **Per-head stride mistakes** (`h * half` instead of `h * D`), or computing the table with fewer threads than `D/2` and no loop: *Wrong Answer* for the larger head sizes (`D = 64, 96, 128, 256` are tested; a block of 32 threads breaks at `D > 64`).
- **A missing `__syncthreads()`** after writing the shared table: threads read table entries that other threads have not written yet. *Wrong Answer*.
- **Accumulating the angle** (`theta += step`) instead of multiplying: the rounding error grows with the position; the large-position tests catch it only when the error exceeds the tolerance, so do not rely on the judge here.

## Going further
Real implementations fuse RoPE into the attention kernels (rotating queries and keys while they are loaded), cache the cos/sin table per position, extend `base` or rescale positions for long contexts (NTK/YaRN scaling), and rotate only part of the head. Related: [Embedding Lookup](#/arena/embedding-lookup), [Softmax Attention](#/arena/softmax-attention), [RMS Norm](#/arena/rms-norm).
