# Puzzle 13: Prefix Sum Across Blocks

## What you will be able to do

Scan an array longer than one block, by scanning each block, scanning the block totals, and adding the totals back.

## See it

Puzzle 12 scanned at most 256 numbers, which is one [[block]]. A longer [[array]] needs many blocks.

A block cannot see the [[shared memory]] of another block, and blocks do not run in a fixed order. So block 5 cannot wait for block 4.

The way out is three steps, each one a separate [[kernel]] launch.

1. Every block scans its own chunk and records the chunk's total.
2. One block scans the totals.
3. Every block except the first adds the total of all the chunks before it.

```viz
{"type": "scan-tree", "title": "Three kernels scan twelve numbers in three chunks", "mode": "blocks", "values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "chunk": 4}
```

Step through it. The last row is the [[prefix sum]] of the whole array. The page also checks it against a plain running sum.

## The idea

Why three launches? A [[barrier]] inside a kernel makes the [[thread|threads]] of one block wait for each other. It does not reach other blocks.

The harness starts the three kernels one after the other, and a launch begins only after the one before it has finished. So the end of a kernel is a barrier for every block. This is the tool for global waiting: end the kernel at the point where all blocks must be done.

With 256 threads per block, the array of totals has at most 256 entries. One more block can scan it with the same kernel. That limits this puzzle to 65536 numbers.

Measured on the {{kernels.machine.gpu}} with 65536 numbers:

```viz
{"type": "chart-measured", "title": "The three launches of the two-level scan", "data": "kernels"}
```

The three launches took {{kernels.series.k1.value : 2}}, {{kernels.series.k2.value : 2}} and {{kernels.series.k3.value : 2}} µs. Together they took {{kernels.series.all.value : 2}} µs, the sum of the three. The step with one block took about as long as the steps with 256 blocks.

## The code you need

```cuda compile
__global__ void scan_blocks(float* out, const float* a, float* block_sums, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;   // index in the whole array; the shared array uses t
    // 1. x[t] = a[i] (0 if i >= size), then the scan from puzzle 12:
    //    each round: read x[t - offset] into a register, barrier, add it, barrier.
    //    Every thread runs this, so no early return.
    // 2. if (i < size): out[i] = x[t]
    // 3. if (block_sums != nullptr && t == TPB - 1): block_sums[blockIdx.x] = x[t]
}

__global__ void add_offsets(float* out, const float* scanned_sums, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // if (blockIdx.x > 0 && i < size): out[i] += scanned_sums[blockIdx.x - 1]
}
```

The last slot `x[TPB - 1]` holds the total of the chunk. Slots without data hold 0, so the total is right for a partial last block too.

`add_offsets` has no barrier and no shared memory. Block 0 has nothing before it, so it adds nothing. `blockIdx.x > 0` is the same for every thread of a block, so it splits no block.

## Your task

Implement both kernels.

- `scan_blocks` writes the inclusive scan of each block's chunk to `out`. If `block_sums` is not null, it also writes the chunk total to `block_sums[blockIdx.x]`.
- `add_offsets` adds `scanned_sums[b - 1]` to every element of block `b`, for `b > 0`.

The rest of the task:


- The harness runs `scan_blocks<<<nb, TPB>>>(out, a, sums, size)`. If `nb > 1` it then runs `scan_blocks<<<1, TPB>>>(sums_scan, sums, nullptr, nb)` and `add_offsets<<<nb, TPB>>>(out, sums_scan, size)`.
- `TPB` is 256 and `nb` is `ceil(size / TPB)`, at most 256. The inputs are whole numbers from 0 to 9.
- Your source must contain `__shared__` and `__syncthreads()`. [[atomic operation|Atomics]] are not allowed.
- Tests: `size` 256 (20 points; one block, no second pass), 1000 (30), 3000 (20) and 65536 (30).
- The checker also runs [[compute-sanitizer]]. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **Adding `scanned_sums[b]` instead of `[b - 1]`.** Only the test with one block passes. The others fail: "out[256] expected 1107 but got 2264".
- **Letting block 0 add too.** It reads `scanned_sums[-1]`, and the memory check reports "Invalid __global__ read of size 4 bytes". The launch fails with cudaErrorIllegalAddress, so the later tests cannot run.
- **No `i < size` guard in `add_offsets`.** Threads past the end write [[out of bounds]]. The tests with 256 and 65536 numbers pass anyway, because both are multiples of 256. The other two report "Something wrote after the end of `out`".

:::details Going deeper
This scheme reads and writes the data twice. Libraries use a single pass called decoupled look-back. Each block publishes its running total, and later blocks read the totals of the blocks before them.

For more than 65536 numbers, apply the idea again: three levels handle 256 cubed, about 16.8 million, numbers.

The same pattern appears in reductions, sorting and merging histograms: work inside each block, summarise, combine the summaries, then apply them.
:::
