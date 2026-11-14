# Puzzle 11: 1D Convolution

## What you will be able to do

Let a block load its own numbers, a halo on the right and a filter into shared memory, then compute from there.

## See it

A **convolution** slides a short list of weights, the **filter**, along a signal. At each position it multiplies the weights with the numbers under them and adds the products. Here `out[i] = a[i]*b[0] + a[i+1]*b[1] + ...`, and a position past the end of `a` counts as 0.

Each [[block]] of 8 [[thread|threads]] makes 8 outputs. The last outputs of a block need numbers that belong to the next block. These extra numbers are the [[halo]], here on the right.

```viz
{"type": "step-kernel", "title": "Block 0 loads its tile, the halo and the filter, then convolves", "code": {"cuda": "__shared__ float tile[15];\n__shared__ float filt[8];\nint t = threadIdx.x;\ntile[t] = a[t];\nif (t < 7) tile[8 + t] = a[8 + t];\nif (t < 8) filt[t] = (t < 3) ? b[t] : 0;\n__syncthreads();\nfloat acc = 0;\nfor (int j = 0; j < 3; ++j) acc += filt[j] * tile[t + j];\nout[t] = acc;"},
 "state": {"a": [4, 1, 5, 2, 7, 3, 8, 6, 2, 9, 4, 1, 3, 5, 7, 2], "b": [1, 2, 3], "tile": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null], "filt": [null, null, null, null, null, null, null, null], "out": [null, null, null, null, null, null, null, null]},
 "steps": [
  {"line": 4, "who": "all eight threads", "note": "Each thread copies its own element of a into the tile. Slot s of the tile holds a[s].", "set": {"tile[0]": 4, "tile[1]": 1, "tile[2]": 5, "tile[3]": 2, "tile[4]": 7, "tile[5]": 3, "tile[6]": 8, "tile[7]": 6}, "read": ["a[0]", "a[1]", "a[2]", "a[3]", "a[4]", "a[5]", "a[6]", "a[7]"]},
  {"line": 5, "who": "threads 0 to 6", "note": "These threads also copy the halo: a[8] to a[14], which belong to block 1. Thread 7 needs a[9], so the halo must be there.", "set": {"tile[8]": 2, "tile[9]": 9, "tile[10]": 4, "tile[11]": 1, "tile[12]": 3, "tile[13]": 5, "tile[14]": 7}, "read": ["a[8]", "a[9]", "a[10]", "a[11]", "a[12]", "a[13]", "a[14]"]},
  {"line": 6, "who": "all eight threads", "note": "Each thread copies one filter value. This filter has 3 values, so slots 3 to 7 get 0.", "set": {"filt[0]": 1, "filt[1]": 2, "filt[2]": 3, "filt[3]": 0, "filt[4]": 0, "filt[5]": 0, "filt[6]": 0, "filt[7]": 0}, "read": ["b[0]", "b[1]", "b[2]"]},
  {"line": 7, "who": "all eight threads", "note": "Wait here until every thread has finished its loads. This wait is {barrier}."},
  {"line": 9, "who": "all eight threads", "note": "Thread t adds filt[j] * tile[t + j] for j = 0, 1, 2. Thread 0 gets 4*1 + 1*2 + 5*3 = 21. Thread 7 reaches into the halo: 6*1 + 2*2 + 9*3 = 37.", "read": ["tile[0]", "tile[1]", "tile[2]", "tile[7]", "tile[8]", "tile[9]"]},
  {"line": 10, "who": "all eight threads", "note": "Each thread writes its result.", "set": {"out[0]": 21, "out[1]": 17, "out[2]": 30, "out[3]": 25, "out[4]": 37, "out[5]": 37, "out[6]": 26, "out[7]": 37}}
 ]}
```

Step through it. The [[tile]] has 15 slots: 8 own elements and 7 halo slots. Here the filter has 3 values, so only 2 halo slots are used, but the [[kernel]] must allow for the longest filter.

## The idea

Two things are used again and again. Neighbouring outputs read overlapping windows of `a`. Every thread reads every value of the filter.

So the block copies its piece of the signal, the halo and the filter into [[shared memory]] once. It waits at a [[barrier]]. Then every thread reads from the copy.

The tile has `TPB + MAX_CONV - 1` slots. `TPB` is the threads per block and `MAX_CONV` is the longest filter, 8. Slots past the end of `a` hold 0, so the cut-off rule needs no special case.

**Does the copy make it faster?** Measured on the {{conv.machine.gpu}}, over {{conv.n / 1000000 : 0}} million floats with an 8-value filter:

```viz
{"type": "chart-measured", "title": "Convolution with and without a shared-memory copy", "data": "conv", "relativeTo": "global_256"}
```

With 256 threads per block the shared version took {{conv.series.tile_256.value : 2}} ms and the global-only version took {{conv.series.global_256.value : 2}} ms. The copy did not help.

Both moved about {{conv.series.tile_256.gbs : 0}} GB/s. The memory can deliver at most {{device.peak_gbs : 0}} GB/s, so both are [[memory-bound]], as in puzzle 9.

With 8 threads per block, the puzzle's value, the shared version took {{conv.series.tile_8.value / conv.series.tile_256.value : 1}} times as long as with 256. Small blocks are slow, as in puzzle 6.

This puzzle teaches the halo and the shared load, not a speed-up.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* a, const float* b, int a_size, int b_size) {
    __shared__ float tile[TPB + MAX_CONV - 1];   // own elements, then the right halo
    __shared__ float filt[MAX_CONV];             // the filter
    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;         // first element of this block
    int i = start + t;
    // 1. tile[t] = a[i], or 0 if i >= a_size
    // 2. if (t < MAX_CONV - 1): tile[TPB + t] = a[start + TPB + t], or 0 past the end
    // 3. if (t < MAX_CONV): filt[t] = b[t] if t < b_size, else 0
    __syncthreads();                             // outside every if
    // 4. if (i < a_size): out[i] = sum of filt[j] * tile[t + j] for j < b_size
}
```

Different threads load different things, and every load is guarded against the end of `a`. The barrier is never inside an `if`. Slot `s` of the tile holds `a[start + s]`.

## Your task

Implement `conv1d(float* out, const float* a, const float* b, int a_size, int b_size)`. For each `i < a_size`, `out[i]` is the sum of `a[i + j] * b[j]` for `j < b_size`, counting only `i + j < a_size`.

- The harness defines `TPB` as 8 and `MAX_CONV` as 8, so do not define them again. The filter has at most 8 values.
- The launch is `<<<ceil(a_size / TPB), TPB>>>`, and the last block may be partial.
- `a` holds whole numbers from -9 to 9 and `b` from -4 to 4, so the sums are exact.
- Your source must contain `__shared__` and `__syncthreads()`.
- Tests: `a_size` 6 with `b_size` 3 (20 points), 15 with 4 (25), 40 with 8 (25), and 10000 with 7 (30).
- The checker also runs [[compute-sanitizer]]. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **No halo.** The first test passes, because it has one block. The others fail: "out[5] expected -7 but got 20".
- **Loads past the end of `a` without a guard.** The memory check reports "Invalid __global__ read of size 4 bytes". The test with 15 elements fails: "out[14] expected 0 but got -5.74704e-16".
- **No barrier.** All {{checks.rows.no_barrier.tests_total}} tests passed on the {{checks.machine.gpu}}, because the 8 threads of this puzzle are one [[warp]]. The checker's barrier rule fails, and the [[race condition|race]] check reports "Potential RAW hazard" warnings.

:::details Going deeper
Convolution layers in neural networks use 2D or 3D filters with many channels. Libraries such as cuDNN use tiling like this, or turn the convolution into a matrix multiply.

A filter longer than the block needs a halo longer than the block. Then one thread must load several halo slots in a loop.

For a small fixed filter, CUDA also has `__constant__` memory, which is fast when all threads read the same address.
:::
