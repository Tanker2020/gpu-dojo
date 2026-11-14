# Puzzle 04: Map 2D

## What you will be able to do

Give each [[thread]] a two-number position in a matrix, turn it into one memory index, and guard both directions.

## See it

A matrix is two-dimensional, so the [[threads]] that process it can be too. Each thread has an `x` and a `y` number. By convention `x` is the column and `y` is the row.

Memory is one long strip, so the matrix is stored row by row. This order is called **row-major**. The picture shows a 5 by 5 matrix and one [[block]] of 8 by 8 threads.

```viz
{"type": "grid-2d", "title": "A 5 x 5 matrix and a block of 8 x 8 threads", "rows": 5, "cols": 5, "block": [8, 8], "variants": ["correct", "guard-col", "guard-row"]}
```

Select a thread. It shows the index `row * 5 + col` that it works on. The strip below is memory, and the thread's cell lights up.

Now choose "Guard checks only col" in the Code list. Threads in the extra rows are [[out of bounds]]: they write after the end of the array.

Choose "Guard checks only row". The extra columns wrap around and write onto the next row.

## The idea

To reach element `(row, col)` of a matrix that is `width` elements wide, skip `row` whole rows, then `col` more elements: `index = row * width + col`.

Put `x` on the columns so that neighbouring threads use neighbouring addresses. A memory access is **coalesced** when neighbouring threads read neighbouring addresses, so the GPU serves them together.

```viz
{"type": "chart-measured", "title": "The same kernel, x as the column and x as the row", "data": "xy", "relativeTo": "x_col"}
```

Measured on the {{xy.machine.gpu}}, on an 8192 by 8192 matrix, with x as the column the [[kernel]] moved {{xy.series.x_col.gbs : 0}} GB/s. With x as the row it moved {{xy.series.x_row.gbs : 0}} GB/s, and took {{xy.series.x_row.value / xy.series.x_col.value : 2}} times as long.

Both versions give the right answer. Swapping the two would even pass this puzzle's tests, because every element gets the same `+ 10`.

## The code you need

A 2D block is described with `dim3`, a small struct of three whole numbers `x`, `y` and `z`. Missing ones are 1.

```cuda compile
__global__ void add_ten_2d(float* out, const float* a, int size) {
    int col = threadIdx.x;
    int row = threadIdx.y;
    if (row < size && col < size) {
        int idx = row * size + col;
        // read a[idx], write out[idx]
    }
}
```

```cuda
dim3 block(8, 8);              // 8 x 8 = 64 threads
add_ten_2d<<<1, block>>>(d_out, d_a, size);
```

A block holds at most {{device.max_threads_per_block}} threads in total: `x * y * z`. So 32 by 32 is the largest square.

The guard must test both directions. A thread is valid only if its row **and** its column are inside the matrix.

## Your task

Implement `add_ten_2d(float* out, const float* a, int size)` so that every element of the `size` by `size` matrix `a` becomes `a + 10` in `out`.

- Both are row-major arrays of `size * size` floats. The input `a` is 0, 1, 2, and so on.
- The launch is one block of `T` by `T` threads, with `T` larger than `size`.
- Tests: `size` 2 with a 3 by 3 block, `size` 5 with 8 by 8, and `size` 30 with 32 by 32.
- A test fails if the known pattern that the harness puts after `out` was changed. The checker also runs [[compute-sanitizer]], worth 30 of the 100 points.

## Common mistakes

- **Guarding one direction.** With only `col < size`, or only `row < size`, every test failed with "Out-of-bounds write". The picture above shows why.
- **Using the block width as the row width.** `row * blockDim.x + col` leaves elements unwritten. For `size` 5 the checker said "9 of 25 values are wrong".
- **Swapping `x` and `y`.** The tests pass. The kernel is still slower on a large matrix, as the chart shows.

:::details Going deeper
A block can also have a third number, `threadIdx.z`, for volumes such as scans or simulations. The limit of {{device.max_threads_per_block}} threads per block still applies to the product.

Puzzle 7 adds many blocks in two directions, and shows the block shape changing the speed.
:::
