# Puzzle 18: Reduce Sum

## What you will be able to do

Sum an array of any length with a fixed number of blocks, and say how many atomic updates each design needs.

## See it

A launch has far fewer [[thread|threads]] than a large array has elements. A **grid-stride loop** lets each thread add several elements: thread `t` adds elements `t`, `t + stride`, `t + 2 * stride` and so on. Here `stride` is the number of threads in the whole [[grid]].

```viz
{"type": "scan-tree", "title": "A grid-stride loop, then a tree: four threads add twelve numbers", "mode": "reduce", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], "threads": 4}
```

Step through it. The four threads stand for all the threads of the launch. Each adds its own numbers into a private sum in a [[register]]. A tree then combines the four sums, as in puzzle 10.

A real launch has thousands of threads, so the combining happens in levels. Each level uses the cheapest tool for its size.

1. A thread keeps a running sum in a register.
2. A [[warp]] adds the sums of its 32 [[lane|lanes]] with [[shuffle|shuffles]], as in puzzle 17.
3. A [[block]] adds its 8 warp sums through [[shared memory]].
4. The grid adds the block sums with one [[atomic operation|atomic]] add per block.

```viz
{"type": "warp-lanes", "title": "A warp adds the running sums of its lanes ({valid} lanes have data)", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5], "valid": 32, "controls": ["valid", "shuffle", "order", "variant"]}
```

## The idea

Each level turns many values into fewer. The last level matters most, because atomic updates to one address happen one after another.

Measured on the {{variants.machine.gpu}}, summing {{variants.n / 1000000 : 1}} million floats with {{variants.blocks : 0}} blocks:

```viz
{"type": "chart-measured", "title": "Time to sum the array, by number of atomic adds", "data": "variants", "relativeTo": "block"}
```

One atomic per element needed {{variants.series.elem.atomics : 0}} updates and took {{variants.series.elem.value / variants.series.block.value : 0}} times as long as one per block. One per thread took {{variants.series.thread.value / variants.series.block.value : 1}} times as long. One per warp was as fast as one per block.

The reference reads {{variants.series.block.gbs : 0}} GB/s of a theoretical {{device.peak_gbs : 0}} GB/s. A sum does one addition per 4 bytes, so it is [[memory-bound]].

How many blocks do you need? Below one block per [[streaming multiprocessor|SM]] it is slower.

From {{grid.series.132.blocks : 0}} blocks up to {{grid.series.4096.blocks : 0}} the time stayed between {{grid.series.1024.value : 3}} and {{grid.series.132.value : 3}} ms. With one thread per element and no loop ({{grid.series.65537.blocks : 0}} blocks) it took {{grid.series.65537.value / grid.series.1024.value : 2}} times as long.

```viz
{"type": "chart-measured", "title": "Time of the reference for different numbers of blocks", "data": "grid", "series": ["33", "66", "132", "1024", "65537"], "relativeTo": "1024"}
```

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* a, int size) {
    __shared__ float warp_sums[8];       // 256 threads = 8 warps
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float sum = 0.0f;
    // 1. for (i = blockIdx.x * blockDim.x + t; i < size; i += blockDim.x * gridDim.x) sum += a[i];
    // 2. sum += __shfl_down_sync(0xffffffff, sum, offset) for offset = 16, 8, 4, 2, 1
    // 3. lane 0 stores sum in warp_sums[warp]
    __syncthreads();                     // outside every if
    // 4. warp 0 only: sum = lane < 8 ? warp_sums[lane] : 0.0f, then the same shuffle with offsets 4, 2, 1
    //    (8 = the warps of a 256-thread block)
    // 5. lane 0 of warp 0: atomicAdd(out, sum)
}
```

`atomicAdd(out, x)` adds `x` to `*out` as one step that no other thread can interrupt. The harness sets `out[0]` to 0 first.

## Your task

Implement `reduce_sum(float* out, const float* a, int size)`: write the sum of all `size` floats into `out[0]`.

- The launch has 256 threads per block and `min(ceil(size / 256), 1024)` blocks.
- Your source must use `atomicAdd` and a shuffle.
- Tests: `size` 1000 (25 points), 300000 (35; more elements than 1024 blocks have threads), 1048576 (20) and 16777219 (20; also timed).
- The checker accepts an error of 1e-5 times the sum of the absolute values. Float sums depend on the order of the additions.
- It also runs [[compute-sanitizer]] with the memory, [[race condition|race]] and [[barrier]] checks. A clean report is worth 20 of 100 points.
- The timed run compares you with the reference. Gold is within 15 percent.

## Common mistakes

- **No grid-stride loop.** Each thread adds one element. The tests with more than 262144 elements fail: "out[0] expected 14443 but got 12549.3".
- **No [[barrier]] before the first warp reads the warp sums.** The sums are wrong, for example "out[0] expected 57.919" with a different wrong value in each run, and the [[race condition|race]] check reports a "Potential RAW hazard".
- **Bugs that the checks do not catch.** A loop that stops one element early passed {{checks.rows.drop_last.tests_passed : 0}} of {{checks.rows.drop_last.tests_total : 0}} tests, because the big tests accept an error of up to {{repeat.tolerance : 0}}. Reading `warp_sums[lane]` for all 32 lanes passed every test and every sanitizer check. Lane 0 never uses lanes 8 and above, but the read is [[out of bounds]].

:::details Going deeper
Float addition is not associative, so another order gives other last digits. In 40 runs on one input the reference gave {{repeat.runs.0.block.distinct : 0}} distinct result. The per-element version gave {{repeat.runs.0.elem.distinct : 0}}, and the worst was {{repeat.worst_error_elem : 3}} away from the double-precision sum. That is far below the accepted error.

Libraries such as CUB avoid atomics. They write one partial sum per block and add the partials in a second launch, so every run gives the same bits. Loading `float4` values and keeping several independent sums per thread can also raise the speed.
:::
