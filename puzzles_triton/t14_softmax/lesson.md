# Puzzle T14: Softmax

## What you will be able to do

Write a softmax that stays correct for large and small scores, by subtracting the row maximum before `exp`.

## See it

**Softmax** turns a row of scores into positive numbers that add up to 1: `exp(x[j])` divided by the sum of all `exp(x[k])`.

A float can overflow to `inf` ([[overflow]]) or lose digits near 0 ([[underflow]]). Subtracting the same number `m` from every score cancels, so the answer is unchanged.

```viz
{"type": "softmax-numerics", "title": "Softmax of 1, 2, 3 plus a shift s, in 32-bit float", "row": [1, 2, 3], "min": -200, "max": 200, "data": "numerics"}
```

The shifts ran on {{numerics.machine.gpu}}. Without the subtraction the output is [[NaN]] for large positive and large negative shifts. With it, the outputs stay {{numerics.rows.p86.stable.0 : 5}}, {{numerics.rows.p86.stable.1 : 5}} and {{numerics.rows.p86.stable.2 : 5}}.

## The idea

Choose `m` as the largest score. Every exponent is then at most 0, so every `exp` is at most 1 and the largest term is 1. The sum is at least 1, so it cannot be 0.

One [[program]] handles one row, and the row fits one [[block]]. In Triton, `BLOCK_SIZE` counts element slots, not [[thread|threads]]: the compiler spreads them over the program's threads, so 8192 slots is fine.

The [[lane|lanes]] past the row still take part in `tl.max` and `tl.sum`, so the load gives them `-inf`. It never wins the maximum, and `exp(-inf - m)` is 0.

`other=-1e38` never wins while every real score is above it, so it happens to pass these ranges. `other=0.0` is wrong only when `exp` [[underflow|underflows]], as in the `[-300, -200]` test.

The [[grid]] is exactly `rows`, so every row is valid and there is no row [[mask]]. The [[kernel]]'s `n_rows` is unused.

Measured on the {{times.machine.gpu}}, over {{times.n}} values in {{times.rows}} rows of {{times.cols}}:

```viz
{"type": "chart-measured", "title": "Softmax: the one-block kernel (ref, the one you write) against block-stride loops of 16 to 256 lanes", "data": "times", "series": ["ref_ms", "b16_ms", "b32_ms", "b64_ms", "b128_ms", "b256_ms"], "relativeTo": "ref_ms"}
```

One block per row took {{times.series.ref_ms.value : 4}} ms. A loop with `BLOCK_SIZE = 32` took {{times.series.b32_ms.value : 4}} ms, {{times.series.b32_ms.value / times.series.ref_ms.value : 2}} times as long.

The reference's largest error over the seven shapes was {{accuracy.series.ref_max.value}} against a float64 softmax. Without the maximum, {{accuracy.nomax_nonfinite}} values were not finite.

## The code you need

```python compile
@triton.jit
def softmax_rows_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # 1. row = tl.program_id(0)
    # 2. cols = tl.arange(0, BLOCK_SIZE)
    # 3. mask = cols < n_cols
    # 4. x = one masked load, with other=-inf
    # 5. m = the row maximum
    # 6. e = exp(x - m)
    # 7. s = the row sum
    # 8. store e / s with the same mask
    pass


def softmax_rows(out, in_, rows, cols):
    # 9. BLOCK_SIZE = triton.next_power_of_2(cols), one program per row
    pass
```

- `tl.max(x, axis=0)` returns one number for the whole block. `tl.sum` does the same.
- `tl.exp` works on a block of values; `x - m` subtracts the same scalar from every lane.
- Use the literal `-float("inf")`. You write the one-block kernel; the loop is only a baseline.
- `triton.next_power_of_2(cols)` rounds up to at least `cols`: 5000 needs 8192 lanes.
- Element `(r, c)` of a row-major matrix lives at flat index `r * cols + c`.
- Launch with `softmax_rows_kernel[(rows,)](out, in_, rows, cols, BLOCK_SIZE=BLOCK_SIZE)`. `out` is written in place; return nothing.

## Your task

Write `softmax_rows_kernel` and `softmax_rows(out, in_, rows, cols)`.

- `in_` and `out` are `rows` x `cols` float32 matrices in row-major order.
- Tests use 1 x 4, 7 x 257, 4 x 1000 in [-100, 100]. They use 3 x 300 in [-300, -200], 2 x 5000, 2 x 300 in [900, 1000], and 2048 x 4096 timed. Those ranges break an answer without the shift.
- Tolerance: absolute error at most 4 times {{accuracy.series.ref_max.value}}; relative error is not counted (rtol 0).
- Tests are 50 points, the memory check 20 and perf 30. Every `tl.load` and `tl.store` needs a [[mask]], and every masked load needs `other=`. Allowed imports: triton, torch, math.
- The memory check fills a [[guard zone]] with a pattern, reads it again, reports illegal-address errors, and checks the inputs are unchanged. It does not cover [[out of bounds|out-of-bounds]] reads, small overruns inside allocator blocks, or writes that land beyond a [[guard zone]], skipping over it. It cannot see [[race condition|races]].
- Perf is scored against the reference [[kernel]]'s time: 30 points within 15 percent, less for slower tiers.

## Common mistakes

- **No maximum subtraction.** Large scores overflow. The checker said "{{checks.runs.no_max_shift.message}}" ({{checks.runs.no_max_shift.verdict}}).
- **Masked lanes filled with `other=0.0`.** For a row whose scores are far below 0, 0 wins the maximum and every `exp` underflows to 0. The checker said "{{checks.runs.max_starts_at_zero.message}}" ({{checks.runs.max_starts_at_zero.verdict}}).
- **A torch operation computes the answer.** A torch softmax or a `copy_` is refused: "{{checks.runs.torch_cheat.message}}" It gave {{checks.runs.torch_cheat.verdict}}.

:::details The same thing in CUDA
[CUDA Puzzle 22](#/puzzles/p22_softmax) computes the same row-wise softmax with one [[block]] per row and [[thread|threads]] that walk over the row. It uses three passes: a block [[reduction]] for the maximum, one for the sum, then a pass that normalizes. Triton writes the two reductions for you; the generated code still uses [[shuffle|warp shuffles]] and a small shared-memory tree across [[warp|warps]].
:::
