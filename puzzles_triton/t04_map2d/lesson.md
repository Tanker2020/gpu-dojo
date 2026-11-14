# Puzzle T04: 2D map

## What you will be able to do

Write a 2D Triton kernel that adds 10 to every element of a matrix stored row by row.

## See it

A matrix is one long array with a **row stride**, the number of elements between row starts. Element `(i, j)` sits at `i * n_cols + j`. A 2D [[grid]] gives each [[program]] the index of its [[block]] along the column axis and along the row axis.

```viz
{"type": "grid-2d", "title": "A {rows} x {cols} matrix covered by blocks of {blockX} x {blockY} elements", "rows": 5, "cols": 7, "block": [4, 4], "controls": ["blockX", "blockY", "rows", "cols"], "variants": ["correct", "flat-rows", "swap-xy", "guard-col", "guard-row"]}
```

Click a cell to highlight the program and [[lane]] that own it.

The sliders set the block and matrix sizes. Use the menu to pick a version of the code. `flat-rows` uses the wrong stride, `swap-xy` swaps the two ids, and the two guard choices drop one side of the [[mask]].

## The idea

A 2D [[kernel]] launch has two axes. `tl.program_id(0)` returns the index of this program's block of columns. `tl.program_id(1)` returns the index of this program's block of rows.

The launch gives column blocks first, then row blocks. Each program builds two vectors: `cols` of column numbers and `rows` of row numbers.

`None` in `rows[:, None]` inserts a length-1 axis, as in NumPy, giving a column of shape `(BLOCK_Y, 1)`. `cols[None, :]` inserts it at the front and becomes a row of shape `(1, BLOCK_X)`.

Multiply the column by `n_cols` and add the row: one offset per element, shape `(BLOCK_Y, BLOCK_X)`. Triton repeats each vector along the other dimension. That repetition is [[broadcasting]].

The sides are not multiples of the block, so the last [[block]] hangs over each edge. The [[mask]] needs both comparisons: `(rows[:, None] < n_rows) & (cols[None, :] < n_cols)`.

One side alone lets [[lane|lanes]] write into the next row or past the buffer. The checker refuses code without a mask before it runs.

The block shape changes the time. Measured on the {{tiles.machine.gpu}} over {{tiles.elements / 1000000 : 1}} million elements, an {{tiles.series.x16y4.label}} took {{tiles.series.x16y4.value : 3}} ms, slower than a {{tiles.series.x64y4.label}} at {{tiles.series.x64y4.value : 3}} ms.

`x64y4` means `BLOCK_X` 64 and `BLOCK_Y` 4. Wider blocks need fewer programs, and `num_warps` also matters; start near 64 by 4.

## The code you need

```python compile
@triton.jit
def add_ten_2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    # 1. cols: this program's column numbers, from tl.program_id(0)
    # 2. rows: this program's row numbers, from tl.program_id(1)
    # 3. offs: rows[:, None] * n_cols + cols[None, :]
    # 4. mask: (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    # 5. load at offs with the mask, add 10.0, store at offs with the same mask
    pass


def add_ten_2d(out, a, n_rows, n_cols):
    # 6. choose BLOCK_X and BLOCK_Y, both powers of two
    # 7. grid = (triton.cdiv(n_cols, BLOCK_X), triton.cdiv(n_rows, BLOCK_Y))
    # 8. pass the tensors straight in; BLOCK_X and BLOCK_Y go as keywords:
    #    add_ten_2d_kernel[grid](out, a, n_rows, n_cols, BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y)
    pass
```

- Axis 0 is the column axis, so the [[grid]] tuple is `(columns, rows)`.
- `tl.arange(0, BLOCK_X)` gives `0, 1, ..., BLOCK_X - 1`; its length must be a power of two.
- `rows[:, None]` is `(BLOCK_Y, 1)` and `cols[None, :]` is `(1, BLOCK_X)`.
- `offs` multiplies the row by the [[stride]] `n_cols`, because row `i` starts at `i * n_cols`.
- `triton.cdiv` rounds up, so the last partial block is started.
- The same 2D mask goes to the load and to the store.
- Inside the kernel they are flat buffers.

## Your task

Write `add_ten_2d_kernel` and `add_ten_2d(out, a, n_rows, n_cols)` so that `out[i, j] = a[i, j] + 10` for every element of a matrix stored row by row.

- `a` and `out` are float32 matrices with `n_rows * n_cols` elements. The input `a` holds whole numbers from 0 to 9.
- The tests pass 2D tensors; the kernel sees flat storage.
- The tests use 1 x 1000, 1000 x 1, 37 x 53, 129 x 257, 1024 x 1024 and 4097 x 8191. The last test is timed.
- Tests are 50 of the 100 points, the memory check 20 and perf 30.
- Every `tl.load` and `tl.store` must have a mask, and no torch operation may compute the answer.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **Using the wrong row stride.** On the 1000 x 1 test rows overlap. The checker said "999 of 1000 values are wrong" and the verdict was Wrong Answer.
- **Leaving out `tl.program_id(1)`.** Every program writes the first block of rows. The checker said "996 of 1000 values are wrong".
- **No mask.** The checker refuses it before it runs and points at the load: "(line 11: tl.load has no mask.)" It gave Memory Error.

:::details The same thing in CUDA
[CUDA Puzzle 04](#/puzzles/p04_map_2d) gives every [[thread]] a column and a row from `blockIdx` and `threadIdx`.

```cuda compile
__global__ void add_ten_2d(float* out, const float* a, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) out[row * cols + col] = a[row * cols + col] + 10.0f;
}
```

CUDA has one index per [[thread]]. The Triton [[kernel]] keeps a whole block of indices in `offs`, and the mask replaces the `if`.
:::
