# Puzzle T15: Layer norm

## What you will be able to do

Normalize each row in three passes, with a per-column weight and bias, and keep the empty lanes out of both sums.

## See it

**Layer norm** turns each row into values with mean 0 and [[variance]] 1, then scales and shifts them:

`y[j] = (x[j] - mean) / sqrt(var + eps) * w[j] + b[j]`.

**Weight** `w[j]` scales the normalized value; **bias** `b[j]` shifts it.

A row of three values in a [[block]] of four [[lane|lanes]]: the fourth lane has no column, but it still takes part in `tl.sum`. It must add 0 to both sums.

```viz
{"type": "thread-grid", "title": "{elements} values in a block of {blockSize} lanes", "threads": 3, "blockSize": 4, "values": [1, 2, 3], "highlight": "i < 3", "controls": ["blockSize"]}
```

## The idea

The mean is the row sum divided by `n_cols`; the [[variance]] is the average of `(x - mean)^2`, also divided by `n_cols`, which is the biased variance. The unbiased form divides by `n_cols - 1`; a constant row is 0 either way. `eps = 1e-5` keeps the division finite at variance 0.

A row can be longer than `BLOCK_SIZE`, so each pass walks over it in chunks with a [[block-stride loop]]: `for start in range(0, n_cols, BLOCK_SIZE)`, with `offsets = start + cols`. One [[program]] handles one row.

In pass 2 a lane past the row has `x = 0`, so `x - mean` is `-mean`; squaring it would add `mean * mean`. `d = tl.where(mask, x - mean, 0.0)` forces that deviation to 0. The same [[mask]] is reused for the loads and store in the output pass.

The divisor is `n_cols`, never `BLOCK_SIZE`: the empty lanes are not part of the row.

Measured on the {{times.machine.gpu}}, over {{times.rows}} rows of {{times.cols}}:

```viz
{"type": "chart-measured", "title": "Layer norm: a block that holds the whole row against narrow loops", "data": "times", "series": ["ref_ms", "b16_ms", "b32_ms", "b64_ms", "b128_ms", "b256_ms", "b1024_ms"], "relativeTo": "ref_ms"}
```

The reference [[kernel]] holds the whole row in one block: {{times.series.ref_ms.value : 4}} ms. A loop with `BLOCK_SIZE = 32` took {{times.series.b32_ms.value : 4}} ms, {{times.series.b32_ms.value / times.series.ref_ms.value : 2}} times as long.

Its largest error over the nine shapes was {{accuracy.series.ref_max.value}}; an unmasked [[variance]] reached {{accuracy.series.unmasked_max.value : 2}}, the unbiased variance {{accuracy.series.unbiased_max.value : 2}}, and the 1.0001-scaled answer {{accuracy.series.scaled_max.value}}.

## The code you need

```python compile
@triton.jit
def layer_norm_kernel(out_ptr, x_ptr, w_ptr, b_ptr, n_rows, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    # 1. row, cols and mask, as in the other row kernels
    # 2. pass 1: load each chunk with other=0.0, add it, mean = tl.sum / n_cols
    # 3. pass 2: d = tl.where(mask, x - mean, 0.0), add d * d, var = tl.sum / n_cols
    # 4. inv = 1.0 / tl.sqrt(var + eps)
    # 5. pass 3: load x, w and b; store (x - mean) * inv * w + b with the mask
    pass


def layer_norm(out, x, w, b, rows, cols):
    # 6. choose BLOCK_SIZE, one program per row, launch
    pass
```

- `tl.where(mask, value, 0.0)` keeps `value` on the real lanes and gives 0 elsewhere. It chooses a value for the sum; it does not skip memory.
- `tl.sqrt(var + eps)` is one scalar for the row.
- `w` and `b` have one entry per column; load the chunk that matches `x`.
- The [[grid]] has one program per row. Every `tl.load` and `tl.store` needs a [[mask]], and every masked load needs `other=`.
- `BLOCK_SIZE` is a power of two and may be smaller or larger than `cols`; the loops and the mask handle both.
- Element `(r, j)` of a row-major matrix lives at flat index `r * cols + j`.

## Your task

Write `layer_norm_kernel` and `layer_norm(out, x, w, b, rows, cols)`.

- `x` and `out` are `rows` x `cols` float32 matrices in row-major order; `w` and `b` are float32 vectors of `cols` values. `eps = 1e-5`, and the variance is biased.
- Tests use 4 x 1, 3 x 3, 5 x 7, 4 x 300, 2 x 1000, and 2 x 5000. One case, 3 x 512, is all 2.5; another, 3 x 1000, is in [-2.5, 2.5]. The timed case is 2048 x 4096.
- Tolerance: absolute error at most 4 times {{accuracy.series.ref_max.value}}, with rtol 0, against the float64 answer.
- Tests are 50 points, the memory check 20 and perf 30. Allowed imports: triton, torch, math.
- The memory check fills a [[guard zone]] with a pattern, reads it again, reports illegal-address errors, and checks the inputs are unchanged. It does not cover [[out of bounds|out-of-bounds]] reads, small overruns inside allocator blocks, or writes that land beyond a [[guard zone]], skipping over it. It cannot see [[race condition|races]].
- Perf is scored against the reference time: 30 points within 15 percent, less for slower tiers.

## Common mistakes

- **Dividing by BLOCK_SIZE.** The empty lanes count as zeros in the mean and the variance. The checker said "{{checks.runs.divide_by_block.message}}" ({{checks.runs.divide_by_block.verdict}}).
- **Not masking `(x - mean)` in the variance pass.** Every empty lane adds `mean * mean`. The checker said "{{checks.runs.unmasked_variance.message}}" ({{checks.runs.unmasked_variance.verdict}}).
- **Unbiased variance.** Dividing by `n_cols - 1` changes every output for a row with non-zero variance; a constant row is unchanged. The checker said "{{checks.runs.unbiased_variance.message}}" ({{checks.runs.unbiased_variance.verdict}}).

:::details The same thing in CUDA
There is no separate CUDA layer-norm puzzle; a CUDA version would use the same per-row [[reduction]] as [CUDA Puzzle 14](#/puzzles/p14_row_sum). It would have one [[block]] per row and a [[block-stride loop]], with a shared-memory tree for the sum. A second [[reduction]] gets the variance, and a third pass writes the output, as in the row-wise softmax of [CUDA Puzzle 22](#/puzzles/p22_softmax).
:::
