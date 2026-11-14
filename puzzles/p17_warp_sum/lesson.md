# Puzzle 17: Warp Sum

## What you will be able to do

Add 32 numbers held by the 32 lanes of a warp with shuffles, with no shared memory and no barrier.

## See it

The GPU runs the [[thread|threads]] of a [[block]] in groups of 32 called [[warp|warps]]. The position of a thread inside its warp is its **lane**, from 0 to 31.

A **shuffle** lets a lane read a value from a [[register]] of another lane in the same warp. In `v += __shfl_down_sync(mask, v, offset)`, lane `L` receives the `v` of lane `L + offset`.

```viz
{"type": "warp-lanes", "title": "A warp adds the values of its lanes ({valid} have data)", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5], "valid": 32, "controls": ["valid", "shuffle", "order", "variant"]}
```

Step through it, then select a lane to follow it. With offsets 16, 8, 4, 2 and 1, lane 0 ends with the sum of all 32 values.

A lane with no lane `L + offset` receives its own value, so the lanes at the top only hold partial sums. You read lane 0 and ignore them.

## The idea

Each shuffle halves the number of lanes that still matter, as in the tree of puzzle 10. After five shuffles, lane 0 holds the sum. The five rounds need no [[shared memory]] and no [[barrier]].

The **mask** `0xffffffff` has one bit per lane. All 32 bits set means that every lane of the warp must reach the shuffle, even a lane without data. If a lane named in the mask has left, CUDA does not define the result.

So lanes without data must not return early. They load 0 and stay, and only the final store needs a guard.

Switch the picture to "return early": the numbers turn into question marks.

Is a shuffle cheap? Measured on the {{latency.machine.gpu}}, in a chain where each step needs the one before:

```viz
{"type": "chart-measured", "title": "Clock cycles for one dependent operation", "data": "latency", "relativeTo": "add"}
```

A shuffle took {{latency.series.shfl.value : 0}} [[clock cycle|cycles]], an add {{latency.series.add.value : 0}} and a load from shared memory {{latency.series.shared.value : 0}}. A shuffle is not as fast as an add. What it saves is the stores, loads and barriers.

Summing the warps of {{sum_small.n / 1000000 : 1}} million floats, which fit in the [[L2 cache]], took {{sum_small.series.shuffle.value : 2}} µs with shuffles and {{sum_small.series.shared.value : 2}} µs with shared memory and barriers. That is {{sum_small.series.shared.value / sum_small.series.shuffle.value : 1}} times as long. With {{sum_large.n / 1000000 : 0}} million floats, memory dominates: {{sum_large.series.shuffle.value : 2}} and {{sum_large.series.shared.value : 2}} ms.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // index in the whole array
    int lane = threadIdx.x & 31;                     // position in the warp, 0 to 31
    // 1. float v = a[i] if i < size, else 0.0f      (no early return)
    // 2. for offset = 16, 8, 4, 2, 1:  v += __shfl_down_sync(0xffffffff, v, offset)
    // 3. if lane == 0 and this warp starts inside the array: out[i / 32] = v
}
```

`threadIdx.x & 31` is the lane, the same as `threadIdx.x % 32`. The warp number in the whole launch is `i / 32`, which is also the output slot. A warp starts inside the array if `i - lane < size`.

## Your task

Implement `warp_sum(float* out, const float* a, int size)`. Each warp sums its 32 elements of `a`, counting elements past `size` as 0, and lane 0 writes the sum to `out[i / 32]`.

- The output has `ceil(size / 32)` elements. The launch is 256 threads per block and `ceil(size / 256)` blocks.
- The inputs are whole numbers from 0 to 9, so the sums are exact.
- Your source must use `__shfl_down_sync` or `__shfl_xor_sync` and must not contain `__shared__`.
- Tests: `size` 32 (20 points), 100 (30; the last warp has 4 elements), 1000 (30) and 1048576 (20).
- The checker also runs the memory check of [[compute-sanitizer]]. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **No guard on the store:** warps past the end of the array write [[out of bounds]]. The tests with 32 and 100 fail, with "Out-of-bounds write! Something wrote after the end of `out`", and the memory check reports "Invalid __global__ write of size 4 bytes".
- **The wrong output slot.** Storing to `out[blockIdx.x]` passes the first test, which has one block. The others fail: "out[0][0] expected 171 but got 139".
- **Bugs that no test or tool caught:** returning early for threads without data passed all {{checks.rows.early_return.tests_total}} tests on the {{checks.machine.gpu}}. The same [[kernel]] gave {{early.wrong_total : 0}} wrong sums and {{early.sanitizer_errors.synccheck : 0}} synccheck errors in a separate run. It is still undefined in CUDA.

:::details Going deeper
The order of the offsets does not matter for lane 0. Offsets 1, 2, 4, 8, 16 also pass all tests, and the picture shows why: each lane still adds a contiguous block of values. With `__shfl_xor_sync` every lane ends with the sum.

Since the Volta GPUs, lanes can run independently, so never assume that a warp moves in lockstep. The `_sync` in the name and the mask say which lanes must arrive.

Puzzle 18 combines warp sums with the tree of puzzle 10.
:::
