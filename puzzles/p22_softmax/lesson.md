# Puzzle 22: Softmax

## What you will be able to do

Write a softmax that stays correct for large and small scores, using three passes over each row and block reductions.

## See it

**Softmax** turns a list of scores into positive numbers that add up to 1. Each output is `exp(x[j])` divided by the sum of all the `exp(x[k])`.

A float has limits. A result that is too large becomes `inf`, an **overflow**. A result too close to 0 loses digits or becomes 0, an **underflow**. Adding the same shift s to every score does not change the true answer. Try it.

```viz
{"type": "softmax-numerics", "title": "Softmax of 1, 2, 3 plus a shift s, in 32-bit float", "row": [1, 2, 3], "shift": 0, "min": -200, "max": 200, "data": "numerics"}
```

Step through the shifts that were run on the GPU. Without the subtraction the output is **NaN** (not a number) for large and for very small s, and wrong for s near -100.

## The idea

Subtracting the same `m` from every score does not change the softmax. Choose `m` as the largest score. Then every exponent is 0 or less, every `exp` is in 0 to 1, and the largest term is exactly 1. The sum is at least 1, so it cannot be 0.

On the {{numerics.machine.gpu}}, at s = -100 the unsubtracted [[kernel]] gave {{numerics.rows.n100.plain.0 : 5}} for the first output. The right value is {{numerics.rows.n100.stable.0 : 5}}. The puzzle allows an error of 1e-6 plus 0.0001 times the value, so this fails without any `NaN`.

One [[block]] handles one row, in three passes:

1. Each [[thread]] finds the maximum of its elements. A block [[reduction]] gives the row maximum `m`.
2. Each thread adds `exp(x - m)` over its elements. A second reduction gives the sum `s`.
3. Each thread writes `exp(x - m) / s`.

Each pass uses a [[block-stride loop]]. A block reduction is a [[shuffle]] butterfly in each [[warp]], then the 8 warp results through [[shared memory]] (puzzles 14 and 17). Every thread needs the answer.

A thread without data must not change the result: for a maximum that is `-INFINITY`, because 0 is wrong when all scores are negative. Reusing the scratch array needs a [[barrier]] first.

Measured on the {{times.machine.gpu}}, {{times.n : 0}} x {{times.n : 0}} matrix:

```viz
{"type": "chart-measured", "title": "Time of softmax over the whole matrix", "data": "times", "relativeTo": "reference"}
```

The naive kernel took {{times.series.naive.value / times.series.reference.value : 1}} times as long. The reference moves {{times.series.reference.gbs : 0}} GB/s of a theoretical {{device.peak_gbs : 0}}. The reference, the version with the faster, less exact `__expf`, and the version without the maximum pass took {{times.series.reference.value : 3}}, {{times.series.fast_exp.value : 3}} and {{times.series.no_max_pass.value : 3}} ms. The three are equal. The kernel waits for memory, not for arithmetic.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* in, int rows, int cols) {
    __shared__ float scratch[8];                       // one slot per warp
    const float* x = in + (size_t)blockIdx.x * cols;   // this block's row
    float* y = out + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, x[j]);
    // block reduction of m: for offset = 16, 8, 4, 2, 1: m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset))
    //   lane 0 stores m in scratch[warp]; __syncthreads(); every thread folds the 8 values
    // second reduction of the sum of expf(x[j] - m); __syncthreads() before scratch is written again
    // y[j] = expf(x[j] - m) / sum
}
```

With `__shfl_xor_sync` every [[lane]] ends with the result. All 256 threads must reach `__syncthreads()`, also when a row is shorter.

## Your task

Implement `softmax_rows(float* out, const float* in, int rows, int cols)`: for each row, `out = exp(x - max) / sum exp(x - max)`.

- The launch has `rows` blocks of 256 threads. A row can be shorter or longer than 256.
- The checker compares with a double-precision CPU result and allows an error of 1e-6 plus 0.0001 times the expected value.
- Tests: 1 x 4 (15 points), 4 x 1000 with scores from -100 to 100 (25), 7 x 257 (20), 3 x 300 with scores from -300 to -200 (20) and 4096 x 4096 (20; also timed).
- [[compute-sanitizer]] runs the memory, [[race condition|race]] and barrier checks. A clean report is worth 20 of 100 points.
- Gold is within 15 percent of the reference.

## Common mistakes

- **No subtraction of the maximum.** The two tests with large scores fail: "out[0][11] expected 0.0118869 but got nan".
- **A running maximum that starts at 0.** Only the test with all-negative scores fails: "out[0][0] expected 2.18799e-41 but got nan".
- **Bugs that the tests miss.** Reusing the scratch array without a barrier passed all tests, but the [[race condition|race]] check reported a "Potential WAR hazard". Returning early from threads without a column passed all {{checks.rows.early_return.tests_total : 0}} tests and every check; CUDA does not define the result.

:::details Going deeper
**Online softmax** finds the maximum and the sum in one pass. Keep a pair `(m, s)`. When a score `x` is larger than `m`, set `s = s * exp(m - x) + 1` and `m = x`. Otherwise add `exp(x - m)` to `s`. Two such pairs can be merged the same way, so it works with block reductions.

FlashAttention uses this idea to update the softmax of a row block by block, without storing the whole row.
:::
