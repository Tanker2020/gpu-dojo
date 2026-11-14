# Puzzle T07: Reductions

## What you will be able to do

Sum a whole block into one number with `tl.sum`, and keep empty lanes from changing the result.

## See it

A **reduction** combines many values into one. Here every matrix row becomes one number: `out[r] = a[r, 0] + ... + a[r, n_cols - 1]`.

Below, ten numbers sit in a [[block]] of sixteen [[lane|lanes]]; the six empty lanes hold 0, which adds nothing.

```viz
{"type": "scan-tree", "title": "A row of ten numbers reduced in sixteen slots", "mode": "reduce", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], "slots": 16}
```

Each round halves the number of values, and the last row holds the sum. Triton builds that tree: one `tl.sum` returns one number for the whole [[block]].

## The idea

`tl.sum(x, axis=0)` adds every lane of `x` and returns a **scalar**, a rank-0 Triton value. The compiler chooses the tree.

The block is usually longer than the row. Lanes past the row still belong to the block and `tl.sum` adds them, so they must carry 0.

A [[mask]] stops the memory access where False. The load still produces a value in every lane. That value is `other`; without it, Triton promises nothing.

`other=0.0` gives every empty lane the identity of addition, so the tree returns the row sum.

Measured on the {{rowsum.machine.gpu}}, over {{rowsum.rows}} rows of {{rowsum.cols}} numbers, one full-row block took {{rowsum.series.full4096.value : 3}} ms. A [[block-stride loop]] of 8 lanes took {{rowsum.series.loop8.value : 3}} ms.

```viz
{"type": "chart-measured", "title": "Row sums: one full-row block against block-stride loops", "data": "rowsum", "series": ["loop8", "loop16", "loop32", "loop128", "loop512", "loop2048", "loop4096", "full4096"], "relativeTo": "full4096"}
```

Relative to the full-row block, the curve is flat from 128 lanes up. The 8-lane loop is slow: its programs need many passes over the row.

## The code you need

```python compile
@triton.jit
def row_sum_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # 1. row = tl.program_id(0)
    # 2. cols = tl.arange(0, BLOCK_SIZE)
    # 3. mask = cols < n_cols
    # 4. load a_ptr + row * n_cols + cols with the mask and other=0.0
    # 5. total = tl.sum(x, axis=0)
    # 6. store total at out_ptr + row, with mask=row < n_rows
    pass


def row_sum(out, a, n_rows, n_cols):
    # 7. BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # 8. launch row_sum_kernel[(n_rows,)](out, a, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    pass
```

- `row * n_cols` is the [[offsets|offset]] of the row's first element.
- `tl.arange(0, BLOCK_SIZE)` numbers the lanes; its length must be a power of two. That is a Triton rule, not a GPU rule.
- `triton.next_power_of_2(n_cols)` is the smallest power of two at least `n_cols`: 300 gives 512.
- `other=0.0` is the value of every masked lane. Adding 0 changes nothing.
- `tl.sum(x, axis=0)` on a 1-D block returns one value, not a one-element block.
- The store mask is the scalar `row < n_rows`, not the column mask. Scalar loads and stores are allowed with a scalar mask.
- The [[grid]] has one program per row. Its store mask is always true, but the checker still requires a mask.

## Your task

Write `row_sum_kernel` and `row_sum(out, a, n_rows, n_cols)` so that `out[r]` is the sum of row `r` of `a`.

- `a` is a **row-major** float32 matrix: each row follows the one before it. Values are whole numbers from 0 to 9; `out` has `n_rows` values.
- The tests use 1 x 6, 6 x 1, 4 x 6, 3 x 1000, 10 x 300, 2 x 5000 and 4097 x 4093. The last test is timed.
- Every intermediate sum is below 2^24, so float32 is exact in any order. Float32 stores every integer up to 2^24 exactly.
- Tests are 50 of the 100 points, the memory check 20 and perf 30. Every load and store needs a [[mask]], and the launch function may not call torch at all.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **`other=1.0`.** Every empty lane adds 1. On the 6-column test, the two empty lanes each add 1: 26 becomes 28; the checker said "out[0] expected 26 but got 28".
- **No mask on the store.** The values were right, but the [[kernel]] refused the code: "(line 16: tl.store has no mask.)" It gave Rule Violated.
- **A grid of `n_cols` programs.** When the matrix has more rows than columns, the extra rows are never summed. The checker said "out[1] expected 7 but got 3.39615e+38"; that value is leftover memory, never written.

:::details The same thing in CUDA
[CUDA Puzzle 14](#/puzzles/p14_row_sum) gives one [[block]] to each row and uses a [[block-stride loop]] plus a shared-memory tree.

```cuda compile
__global__ void row_sum(float* out, const float* a, int rows, int cols) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    int row = blockIdx.x;
    float sum = 0.0f;
    if (row < rows) {
        const float* r = a + (size_t)row * cols;
        for (int c = t; c < cols; c += TPB) sum += r[c];
    }
    partial[t] = sum;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0 && row < rows) out[row] = partial[0];
}
```

The CUDA block has 256 [[thread|threads]]; each [[thread]] adds several columns in a block-stride loop. Triton keeps the whole row in one block of values, and `tl.sum` builds the tree. The Triton version needs no `__shared__` array and no explicit [[barrier]].

In this Triton [[kernel]] `row * n_cols` is a 32-bit product. It overflows above 2^31 elements, so a matrix that large needs a 64-bit offset. The tests stay far below that, so the reference keeps 32-bit indices; the CUDA panel uses `(size_t)` for the same reason.
:::
