# Puzzle 07: Blocks 2D

## What you will be able to do

Cover a matrix of any shape with a 2D grid of 2D blocks, and avoid the most common indexing bug: mixing up rows and columns.

## See it

Combine the last two puzzles. Matrices are 2D, so use 2D [[blocks]]. Matrices can be large, so use many of them.

The result is a 2D [[grid]] of 2D blocks. Each direction works on its own. Enough blocks go across to cover the columns, and enough go down to cover the rows.

```viz
{"type": "grid-2d", "title": "A {rows} x {cols} matrix covered by {blockX} x {blockY} blocks", "rows": 5, "cols": 7, "block": [3, 3], "controls": ["blockX", "blockY", "rows", "cols"], "variants": ["correct", "flat-rows", "swap-xy", "guard-row"]}
```

Select a [[thread]] and read its arithmetic. Change the matrix or the blocks with the sliders. Edge blocks hang over the matrix, and their [[threads]] are hatched.

Now try the wrong versions in the Code list. Each one leaves cells of memory unwritten or written twice.

## The idea

Each direction uses the formula from puzzle 6:

```
col = blockIdx.x * blockDim.x + threadIdx.x
row = blockIdx.y * blockDim.y + threadIdx.y
```

The grid size is rounded up in each direction:

```
grid = (ceil(cols / blockDim.x), ceil(rows / blockDim.y))
```

**The row and column trap.** The matrix has 5 rows and 7 columns, but the grid is 3 blocks across and 2 down.

The x size of the grid comes from the columns, and the y size from the rows. This is the opposite of the usual "rows by columns" order.

Two mistakes follow. A [[kernel]] may use `x` for the row. Or it may flatten with the wrong width: `row * rows + col` instead of `row * cols + col`.

On a square matrix both can look right. This puzzle's tests use matrices that are not square.

The block shape matters for speed too. All six shapes in the chart have 256 threads.

```viz
{"type": "chart-measured", "title": "Six block shapes of 256 threads (8192 x 8192 matrix)", "data": "shape", "relativeTo": "shape_16x16"}
```

Measured on the {{shape.machine.gpu}}, a block 32 threads wide took {{shape.series.shape_32x8.value : 2}} ms. A block 1 thread wide took {{shape.series.shape_1x256.value / shape.series.shape_32x8.value : 1}} times as long. Wide blocks let neighbouring threads read neighbouring addresses, which is [[coalesced]] access from puzzle 4.

## The code you need

```cuda compile
__global__ void add_ten_2d_blocks(float* out, const float* a, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        int idx = row * cols + col;   // a row is cols elements wide
        // read a[idx], write out[idx]
    }
}
```

The launch uses `dim3` for both sizes:

```cuda
dim3 block(16, 16);                    // 256 threads
dim3 grid((cols + 15) / 16, (rows + 15) / 16);
add_ten_2d_blocks<<<grid, block>>>(d_out, d_a, rows, cols);
```

A block holds at most {{device.max_threads_per_block}} threads in total.

## Your task

Implement `add_ten_2d_blocks(float* out, const float* a, int rows, int cols)`. Add 10 to every element of the row-major `rows` by `cols` matrix `a`, and write it to `out`.

- Both arrays hold `rows * cols` floats. The input `a` is 0, 1, 2, and so on.
- The harness launches `grid = (ceil(cols / bx), ceil(rows / by))` blocks of `bx` by `by` threads:

| matrix | block | grid |
|---|---|---|
| 5 x 7 | 3 x 3 | 3 x 2 |
| 64 x 48 | 16 x 16 | 3 x 4 |
| 1000 x 777 | 16 x 16 | 49 x 63 |

- A test fails if the known pattern that the harness puts after `out` was changed. The checker also runs [[compute-sanitizer]], worth 30 of the 100 points.

## Common mistakes

- **Flattening with `rows`.** `row * rows + col` leaves elements unwritten. For the 5 by 7 matrix the checker said "8 of 35 values are wrong".
- **Swapping `x` and `y`.** `row` from the x direction fails on non-square matrices. The checker said "5 of 35 values are wrong".
- **Guarding only the row.** Columns past the end write [[out of bounds]]. The 64 by 48 test passes, because 48 is a multiple of 16, but the other two fail.

:::details Going deeper
Almost every image kernel starts with these few lines of index code: blur, resize and colour conversion all do.

With puzzles 1 to 7 you can map any amount of data, in one or two directions, onto threads and blocks. The next puzzle lets the threads of a block work together.
:::
