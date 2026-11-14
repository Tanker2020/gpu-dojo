# Puzzle T05: Broadcast

## What you will be able to do

Build a matrix block from a row vector and a column vector, and say why a program loads each short input once.

## See it

Each output element depends on one value from its column and one from its row. The picture draws the row vector `a` along the top and the column vector `b` at the left. Output `(i, j)` is `a[j] + b[i]`.

```viz
{"type": "grid-2d", "title": "A {rows} x {cols} matrix from a row and a column", "mode": "broadcast", "rows": 4, "cols": 8, "block": [4, 4], "a": [1, 2, 3, 4, 5, 6, 7, 8], "b": [0, 100, 200, 300], "controls": ["blockX", "blockY"]}
```

Select an output cell. Cells in the same column (drawn dashed) read the same top value; cells in the same row (drawn solid) read the same left value.

Move the sliders to change the [[block]] size. Each cell still reads one value from each vector.

## The idea

Each input is indexed by one number; the output by two. `a` is a row vector of `n_cols` values and `b` a column vector of `n_rows` values. Output `(i, j)` is `a[j] + b[i]`.

Inside the [[kernel]], `a` has shape `(BLOCK_X,)` and `b` has shape `(BLOCK_Y,)`. `None` inserts a length-1 axis, as in NumPy: `a[None, :]` is `(1, BLOCK_X)` and `b[:, None]` is `(BLOCK_Y, 1)`.

That changes the shape, not the data. Triton repeats each value along the missing axis, giving a `(BLOCK_Y, BLOCK_X)` [[block]]. The repetition is [[broadcasting]].

Inside one program, the broadcast adds no loads. Across programs, each row-block re-reads the same `a` values and each column-block re-reads the same `b` values.

`out` is row-major, so `(i, j)` is at `i * n_cols + j`; `n_cols` is the distance between rows.

The [[mask|masks]] work as in T04. The load of `a` uses `cols < n_cols`, the load of `b` uses `rows < n_rows`. The store mask is `rmask[:, None] & cmask[None, :]`.

Measured on the {{shapes.machine.gpu}} over {{shapes.elements / 1000000 : 1}} million outputs, the {{shapes.series.x32y8.label}} took {{shapes.series.x32y8.value : 3}} ms. T04's full-matrix map took {{shapes.series.flat.value : 3}} ms. The [[broadcasting|broadcast]] writes the same output from two short vectors, so its cost is mostly the write.

`x32y8` means `BLOCK_X` 32 and `BLOCK_Y` 8.

```viz
{"type": "chart-measured", "title": "Broadcast against a full matrix read", "data": "shapes", "series": ["x16y4", "x32y8", "flat"], "relativeTo": "x32y8"}
```

## The code you need

```python compile
@triton.jit
def broadcast_add_kernel(out_ptr, a_ptr, b_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    # 1. cols and rows: this program's column numbers and row numbers
    # 2. cmask = cols < n_cols; rmask = rows < n_rows
    # 3. a_vals = load a at cols with cmask; b_vals = load b at rows with rmask
    # 4. the 2D sum is b_vals[:, None] + a_vals[None, :]
    # 5. store it at rows[:, None] * n_cols + cols[None, :],
    #    with mask = rmask[:, None] & cmask[None, :]
    pass


def broadcast_add(out, a, b, n_rows, n_cols):
    # 6. choose BLOCK_X and BLOCK_Y, both powers of two
    # 7. grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))
    # 8. launch broadcast_add_kernel[grid](out, a, b, n_rows, n_cols, BLOCK_X=..., BLOCK_Y=...)
    pass
```

- `a_vals` has length `BLOCK_X`, `b_vals` has length `BLOCK_Y`; each load returns a 1D vector.
- `b_vals[:, None]` is `(BLOCK_Y, 1)` and `a_vals[None, :]` is `(1, BLOCK_X)`.
- `BLOCK_X` and `BLOCK_Y` must be powers of two, because `tl.arange` needs a power-of-two length. The matrix sides need not be.
- `triton.cdiv` is ceiling division: the blocks needed to cover an axis.
- The offsets are `rows[:, None] * n_cols + cols[None, :]`.

## Your task

Write `broadcast_add_kernel` and `broadcast_add(out, a, b, n_rows, n_cols)` so that `out[i, j] = a[j] + b[i]`.

- `a` has `n_cols` float32 values and `b` has `n_rows` values. The test inputs are whole numbers from 0 to 9.
- `out` is preallocated; write into it and return nothing.
- The tests are 1 x 1000 (one row), 1000 x 1 (one column), 5 x 7 and 129 x 257. Larger cases are 1024 x 1024 and 4097 x 8191; the last is timed.
- Tests are 50 points, the memory check 20 and perf 30.
- Do not call torch in `broadcast_add`, and do no arithmetic on `out`, `a` or `b`.
- Every `tl.load` and `tl.store` needs a mask.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **Swapping the two vectors.** A pointer paired with the other vector's mask can read past the shorter vector; those bytes often decode to [[NaN]]. Keep `a` with `cols` and `b` with `rows`.
- **Leaving out `tl.program_id(1)`.** Every program writes the first rows again. On the 1000 x 1 test, the checker said "992 of 1000 values are wrong".
- **A row mask that uses `<=`.** One extra row is written past the matrix. The checker said "Out-of-bounds write!" and gave Memory Error.

:::details The same thing in CUDA
[CUDA Puzzle 05](#/puzzles/p05_broadcast) broadcasts a row and a column over a square matrix. The code below uses this lesson's names.

```cuda compile
__global__ void broadcast_add(float* out, const float* a, const float* b, int n_rows, int n_cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n_rows && col < n_cols) out[row * n_cols + col] = a[col] + b[row];
}
```

In CUDA each [[thread]] loads its two values as scalars. Triton loads one vector from each input per program and repeats the values across the block in [[register|registers]].
:::
