## Overview
The Walsh-Hadamard transform multiplies a vector by the matrix `H_n` of +1/−1 entries. Done naively that costs `n²` operations; the **fast Walsh-Hadamard transform** (FWHT) needs only `n log2(n)`: `log2(n)` rounds ("butterfly stages") in which element `i` and element `i + h` are replaced by their sum and difference, for `h = 1, 2, 4, ..., n/2`. It is the same dataflow as an FFT without the twiddle factors. On a GPU it is used to rotate LLM weights and activations (QuaRot, QuIP) so that outliers are spread out before quantization, in which case it runs on every row of a large matrix.

The arithmetic is trivial (`n log n` additions); what matters is **where the data lives between stages**. There are 10 to 13 stages, and every stage needs the output of the previous one, so a row has to be shuffled between threads `log n` times. The fast solution keeps the row on chip for all stages and touches DRAM exactly twice (one read, one write); the naive one passes through DRAM `log n` times.

Useful earlier puzzle: [Puzzle 12](#/puzzles/p12_prefix_sum) (stages with barriers in shared memory).

## Approach 1: one kernel launch per stage
### Intuition
Each stage is a trivial elementwise kernel: thread `b` takes butterfly number `b`, reads two elements, writes two. Launch it `log2(n)` times; the launch boundary is the barrier.

### Implementation
```include cuda/naive.cu
```

### Complexity
`n log n` additions but `log2(n)` full passes over the matrix: `8 · log2(n)` bytes of traffic per element (read and write per stage). For `n = 1024` that is ten times the traffic of the best kernel. Rows are small (a 4 KB row fits in L1), but the stages are separate kernels, so the data goes to L2/DRAM between them.

## Approach 2: a row in shared memory, one block per row
### Intuition
Load a row into shared memory once, run all stages there with one `__syncthreads()` between stages (a stage reads values written by other threads in the previous one), write the row once. The butterflies of one stage touch disjoint pairs, so no two threads write the same element.

### Implementation
```include cuda/alt_row_per_block.cu
```

### Complexity
`n log n` additions, `8` bytes per element of DRAM traffic. For `n ≥ 1024` this is already at the memory limit. For small rows (`n = 64`) a 256-thread block has only 32 butterflies per stage, so 7/8 of the threads idle and the block-launch overhead per row dominates: 3.2 times slower than the solution on `n = 64`.

## Approach 3: several short rows per block (the solution)
### Intuition
Same kernel, but a block takes `R = 512 / n` rows (for `n < 512`), so that it always has at least 256 butterflies per stage. The rows are laid out contiguously in shared memory and, because `n` is a power of two, the butterflies of a stage never cross a row boundary. The last block may have fewer rows (zero-padded in shared memory, and not stored).

### Implementation
```include cuda/solution.cu
```

### Complexity
`n log n` additions, 8 bytes per element of traffic, `log2(n)` barriers per block. The shared-memory phase costs a few instruction issues per butterfly but is hidden behind the memory transfer: all three benchmarks run at 610 to 620 GB/s.

## Performance on your GPU
```perf-table
```
`M = 65,536, n = 1024`: the solution takes 0.863 ms (622 GB/s counted at 8 bytes per element, 93% of peak); the one-row-per-block version 0.861 ms; the stage-per-launch version 9.25 ms (10.7 times slower). `M = 8,192, n = 8192`: 0.871, 0.873 and 11.9 ms (13.7 times). `M = 1,000,000, n = 64`: 0.825 ms, 2.69 ms and 5.24 ms: the packing of rows is what saves the small-row case.

## Common mistakes
- **Wrong butterfly index** (e.g. `i = 2b` for every stage): pairs elements that are not `h` apart. *Wrong Answer* on the first example.
- **Missing the last stage** (`h < n/2` in the loop bound) or normalizing with `1/√n`: the specification is the unnormalized transform. *Wrong Answer* on the first example.
- **Missing barrier between stages**, or between the load and the first stage: a thread reads an element before its neighbour has written it. *Wrong Answer* from the first test with several warps per row (`n = 1024`), and racecheck would flag it as well.
- **Unguarded load for the last (partial) block** in the packed layout: reads past `x` (*Memory Error*, with correct outputs); unguarded store: writes past `y` (*Wrong Answer*, out-of-bounds canary).
- **`R = 512 / n` without the `max(1, ...)`**: `R` becomes 0 for `n ≥ 1024`, an empty launch. *Runtime Error*.
- **A later stage that reads `x` again instead of its predecessor's output** (multi-kernel version): the stages do not compose. *Wrong Answer*.
- **Not exact**: the checker data are small integers, so summation order does not matter; with random floats the result depends slightly on the order of the stages. The tolerance is `0.001` for that reason.

## Going further
The transform generalizes to the non-power-of-two sizes of QuaRot by a Kronecker product with a small dense Hadamard matrix. High-performance versions (the `fast-hadamard-transform` kernels) do the first three or four stages in registers of one thread (each thread owns 8 or 16 elements and no shuffle is needed for them), the next five in warp shuffles, and only the remaining ones in shared memory. The same structure computes the FFT, the number-theoretic transform and sorting networks. Related: [Prefix Sum](#/arena/prefix-sum).
