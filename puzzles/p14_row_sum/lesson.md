# Puzzle 14: Row Sum

## What you will be able to do

Sum every row of a matrix with one block per row, where each thread first adds a share of the row.

## See it

To sum the rows of a matrix, give each row to one [[block]]. The blocks are independent, because no row needs another row. The [[thread|threads]] of a block share one row.

A row can be longer than the block, so each thread adds several columns.

Thread `t` takes columns `t`, `t + TPB`, `t + 2 * TPB` and so on, where `TPB` is the number of threads per block. This is a **block-stride loop**.

```viz
{"type": "scan-tree", "title": "One block sums a row of ten numbers with four threads", "mode": "reduce", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], "threads": 4}
```

Step through it. In pass 3 only threads 0 and 1 have a column left.

Then the four private sums go into [[shared memory]], and the tree from puzzle 10 combines them.

## The idea

Each thread keeps its running sum in a [[register]], so the loop needs no [[barrier]]. The barrier comes only after the loop. For a row of 4096 and 256 threads, each thread adds 16 numbers, and then the tree needs 8 rounds.

A thread with no column has the sum 0, so it can join the tree without changing the result. This is why a row of 6 columns works with 256 threads.

In each pass, neighbouring threads read neighbouring columns. Reads like that are [[coalesced]].

Does it matter here? Measured on the {{rowsum.machine.gpu}}, with one version in which each thread sums its own contiguous piece of the row instead:

```viz
{"type": "chart-measured", "title": "Row sums on two shapes, two ways of reading", "data": "rowsum", "series": ["s4096x4096_block_stride", "s4096x4096_chunks", "s4x16M_block_stride", "s4x16M_chunks"], "relativeTo": "s4096x4096_block_stride"}
```

With 4096 rows of 4096 numbers both versions took the same time, {{rowsum.series.s4096x4096_block_stride.value : 3}} and {{rowsum.series.s4096x4096_chunks.value : 3}} ms. The difference did not show.

With 4 rows of 16777216 numbers it mattered: {{rowsum.series.s4x16M_block_stride.value : 2}} ms against {{rowsum.series.s4x16M_chunks.value : 2}} ms. Both are far below the {{device.peak_gbs : 0}} GB/s that the memory can reach in theory. There are only 4 blocks, so at most 4 of the {{device.sms : 0}} [[streaming multiprocessor|multiprocessors]] have work.

So one block per row suits many rows. For few long rows you would use several blocks per row, as in puzzle 13.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* a, int rows, int cols) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    int row = blockIdx.x;                     // one block per row
    const float* r = a + (size_t)row * cols;  // start of this row
    float sum = 0.0f;                         // private to this thread
    // 1. for (int c = t; c < cols; c += TPB): sum += r[c]
    // 2. partial[t] = sum, then __syncthreads()
    // 3. the tree from puzzle 10, on partial: for stride = TPB / 2 down to 1,
    //    if (t < stride) partial[t] += partial[t + stride]; then __syncthreads()
    // 4. if (t == 0): out[row] = partial[0]
}
```

The `(size_t)` makes the row offset 64 bits wide, so a large matrix does not overflow a 32-bit `int`. In step 1 the loop step is `TPB`, the block size, not 1.

## Your task

Implement `row_sum(float* out, const float* a, int rows, int cols)` so that `out[r]` is the sum of row `r` of `a`, a row-major matrix.

- `TPB` is 256 and the launch is `<<<rows, TPB>>>`: one block per row. A row can be shorter or longer than 256.
- The inputs are whole numbers from 0 to 9, so the sums are exact.
- Your source must contain `__shared__` and `__syncthreads()`. [[atomic operation|Atomics]] are not allowed.
- Tests: 4 by 6 (25 points), 3 by 1000 (30), 10 by 300 (20) and 512 by 4096 (25).
- The checker also runs [[compute-sanitizer]]. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **Reading only column `t`.** The test with 6 columns passes, because 6 is below 256. The others fail: "out[0][0] expected 4546 but got 1150".
- **A loop step of 1 instead of `TPB`.** Every column is added by many threads, and all tests fail: "out[0][0] expected 45 but got 172".
- **A loop that runs past the end of the row.** It adds numbers from the next row. The tests fail and the memory check reports "Invalid __global__ read of size 4 bytes".

:::details Going deeper
Softmax and layer normalisation are row reductions: a sum, a maximum or a mean for each row, then one pass over the row. Puzzle 22, softmax, is built from row reductions.

The last 32 values of the tree can use [[warp]] [[shuffle|shuffles]] instead of shared memory, as puzzle 17 shows.

A column sum with one block per column would read with a large [[stride]], so you would change the mapping instead.
:::
