# Puzzle 05: Broadcast

## What you will be able to do

Write a kernel whose inputs are shorter than its output, and say how many times each input value is read.

## See it

**Broadcasting** combines arrays of different shapes. Here a row `a` and a column `b` make a whole matrix: `out[row][col] = a[col] + b[row]`.

The column number picks the value from `a`. The row number picks the value from `b`. Each output element has its own [[thread]].

```viz
{"type": "grid-2d", "title": "A 6 x 6 matrix from a row a and a column b", "mode": "broadcast", "rows": 6, "cols": 6, "block": [8, 8], "a": [1, 2, 3, 4, 5, 6], "b": [0, 100, 200, 300, 400, 500]}
```

Select a thread. The dashed threads share its column, so they read the same `a[col]`. The solid threads share its row, so they read the same `b[row]`.

## The idea

The output has `size * size` elements. The inputs hold only `size` values each.

So `size` threads read each value of `a`, one per row. Likewise `size` threads read each value of `b`, one per column.

Is that expensive? Measure it. The chart compares the broadcast [[kernel]] with a kernel that writes the same matrix and reads nothing.

```viz
{"type": "chart-measured", "title": "Filling an 8192 x 8192 matrix", "data": "bcast", "relativeTo": "write_only"}
```

Measured on the {{bcast.machine.gpu}}: the kernel that reads `a` and `b` took {{bcast.series.broadcast_add.value : 3}} ms, and the one that only writes took {{bcast.series.write_only.value : 3}} ms. The repeated reads added {{(bcast.series.broadcast_add.value / bcast.series.write_only.value - 1) * 100 : 0}} percent.

The profiler explains it. {{profile.rows.broadcast_add.l1_hit_pct : 0}} percent of the loads were found in the [[L1 cache]]. The first read of a value fetches it, and the later reads are served by the [[cache]].

Writing the large output is the real cost.

When many threads need the same data, load it once and share it. Puzzle 8 shows how to do that by hand.

## The code you need

Nothing is new. `a` and `b` have one index each, and only `out` uses two.

```cuda compile
__global__ void broadcast_add(float* out, const float* a, const float* b, int size) {
    int col = threadIdx.x;
    int row = threadIdx.y;
    if (row < size && col < size) {
        float x = a[col];   // depends on the column only
        float y = b[row];   // depends on the row only
        // write out[row * size + col]
    }
}
```

Use `x` for the column and `y` for the row, as in puzzle 4. Guard both directions.

## Your task

Implement `broadcast_add(float* out, const float* a, const float* b, int size)`. The result is `out[row][col] = a[col] + b[row]`.

- The input `a` is a row of `size` floats. The input `b` is a column of `size` floats. The output `out` is a row-major `size` by `size` matrix.
- The launch is one [[block]] of `T` by `T` threads, with `T` larger than `size`. Tests: `size` 2 with `T` 3, `size` 6 with 8, and `size` 31 with 32.
- The test uses `a` = 1, 2, 3, and so on, and `b` = 0, 100, 200, and so on. A mix-up of the two shows at once.
- A test fails if the known pattern that the harness puts after `out` was changed. The checker also runs [[compute-sanitizer]], worth 30 of the 100 points.

## Common mistakes

- **Swapping `a` and `b`.** `out[row][col] = a[row] + b[col]` gives the transposed matrix. The checker said "out[0][1] expected 2 but got 101".
- **No guard.** The spare threads write [[out of bounds]]. The checker said "Out-of-bounds write" for `size` 2 and `size` 6.

:::details Going deeper
Libraries that broadcast tensors use the same index arithmetic. In NumPy and PyTorch, a broadcast dimension gets a step of zero, so every position along it reads the same value.

Puzzle 16 applies the idea of loading shared data once to matrix multiply.
:::
