## Overview
With interleaved (array-of-structures) points, thread `i` reads `p[3i]`, `p[3i+1]`, `p[3i+2]`. The classic advice is that this stride-3 pattern is uncoalesced and should be fixed with a shared-memory transposition. On this GPU the advice turns out to matter very little, and measuring that is the point of the problem ([Puzzle 6](#/puzzles/p06_blocks) for the mapping).

## Approach 1: One thread per point
### Intuition
Each thread loads six floats (three from `p`, three from `q`), computes the squared distance and a `sqrtf`. In one load instruction the lanes touch addresses 12 bytes apart, but the three loads of a warp together cover exactly the contiguous bytes of 32 points, and the L1 cache keeps the lines between the three instructions, so DRAM traffic is not amplified.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `28 * N` bytes (24 in, 4 out), 9 FLOP per element and one square root. Memory-bound.

## Approach 2: Coalesced staging in shared memory
### Intuition
Each block first copies its `3 * blockDim.x` contiguous floats of `p` and `q` into shared memory with fully coalesced loads, then each thread reads its triple from shared memory. This is the textbook AoS-to-SoA transposition.

### Implementation
```include cuda/alt_shared.cu
```

### Complexity
- The same DRAM traffic; extra shared memory traffic and a barrier, with no benefit on this hardware.

## Performance on your GPU
```perf-table
```
N = 16,000,000: 448 MB of traffic. Measured: the direct kernel 0.715 ms (627 GB/s), the shared-memory kernel 0.710 ms. There is no gap to optimize (`perf` is off), because the L1 turns the stride-3 pattern into full-line transfers. Real wins come from the data layout: converting the data to structure-of-arrays, or padding points to `float4` so each load is one 16-byte vector.

## Common mistakes
- **Reading as SoA** (`p[i]`, `p[i + N]`, `p[i + 2N]`): reads the wrong data. *Wrong Answer*.
- **Forgetting `sqrtf`** (returning the squared distance): *Wrong Answer*.
- **Index `3 * i + c` overflow** for huge `N`: the constraint caps `N` at 100M, so `3N` fits in `int`; larger sizes need `size_t`.
- **Pairing point `i` of `p` with point `i + 1` of `q`** (off-by-one in the stride): *Wrong Answer*.
- **Shared-memory staging with a missing tail guard**: the last block reads past the arrays. *Memory Error* or *Wrong Answer*.

## Going further
Prefer SoA for compute kernels and `float4`-padded AoS (`x, y, z, w` with one unused component) when random access to whole points is needed; both give aligned vector loads. This is also why GPU graphics APIs pad `vec3` to 16 bytes. See Interleave and RGB to Grayscale.
