# Puzzle 09: Pooling

## What you will be able to do

Compute each output from a window of neighbouring inputs, by loading a tile and its halo into shared memory.

## See it

A **stencil** computes each output from a small window of inputs. Here the window is three elements: `out[i] = a[i-2] + a[i-1] + a[i]`.

Look at [[block]] 1 of a 16 element array, with 8 [[threads]] per block. Thread 0 needs `a[6]` and `a[7]`, which belong to block 0.

A block cannot see the [[shared memory]] of another block, so it loads those two itself. They are called the **halo**. The block keeps its own elements and the halo together in a [[tile]].

```viz
{"type": "step-kernel", "title": "Block 1 loads its tile and the halo, then sums three neighbours", "code": {"cuda": "__shared__ float tile[10];\nint t = threadIdx.x;\nint start = blockIdx.x * blockDim.x;\nint i = start + t;\ntile[t + 2] = a[i];\nif (t < 2) tile[t] = a[start - 2 + t];\n__syncthreads();\nout[i] = tile[t] + tile[t + 1] + tile[t + 2];"}, "state": {"a": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], "tile": [null, null, null, null, null, null, null, null, null, null], "out": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null]}, "steps": [{"line": 5, "who": "all eight threads of block 1", "note": "Each thread copies its own element into the tile, two slots to the right. Slots 2 to 9 are filled.", "set": {"tile[2]": 5, "tile[3]": 3, "tile[4]": 5, "tile[5]": 8, "tile[6]": 9, "tile[7]": 7, "tile[8]": 9, "tile[9]": 3}, "read": ["a[8]", "a[9]", "a[10]", "a[11]", "a[12]", "a[13]", "a[14]", "a[15]"]}, {"line": 6, "who": "threads 0 and 1", "note": "These two threads also fetch the halo: a[6] and a[7] belong to block 0, but block 1 needs them.", "set": {"tile[0]": 2, "tile[1]": 6}, "read": ["a[6]", "a[7]"]}, {"line": 7, "who": "all eight threads", "note": "Wait here until every thread has finished its loads. This wait is {barrier}."}, {"line": 8, "who": "all eight threads", "note": "Each thread adds three neighbouring slots of the tile. Thread 0 adds slots 0, 1 and 2.", "set": {"out[8]": 13, "out[9]": 14, "out[10]": 13, "out[11]": 16, "out[12]": 22, "out[13]": 24, "out[14]": 25, "out[15]": 19}, "read": ["tile[0]", "tile[1]", "tile[2]", "tile[3]", "tile[4]", "tile[5]", "tile[6]", "tile[7]", "tile[8]", "tile[9]"]}]}
```

Step through it. The tile has 10 slots: 2 for the halo and 8 for the block's own elements. In block 1, `start` is 8 and `t` runs from 0 to 7. The wait in step 3 comes before any thread reads the tile.

## The idea

Each input is used by three outputs. If every thread reads its three inputs from [[global memory]], each input is fetched three times. With a tile, the block fetches each input once and the threads read from shared memory.

The tile has `TPB + 2` slots, where `TPB` is the number of threads per block. Every thread loads its own element. A few threads also load the halo.

Different threads may do different loads, but all of them must reach the [[barrier]].

Two edge rules keep every slot filled. Block 0 has no elements before the array, so its halo is 0. In the last, partial block, threads with `i >= size` store 0.

**Does the tile make it faster?** Measured on the {{pool.machine.gpu}}, over {{pool.n / 1000000 : 0}} million elements:

```viz
{"type": "chart-measured", "title": "Sliding-window sum with and without a shared-memory tile", "data": "pool", "relativeTo": "global_256"}
```

With 256 threads per block the tile version took {{pool.series.tile_256.value : 2}} ms and the version that reads global memory took {{pool.series.global_256.value : 2}} ms. The tile did not help. It needs {{profile.rows.global.global_ld_instructions / profile.rows.tile.global_ld_instructions : 1}} times fewer load instructions, but the [[L1 cache]] already served {{profile.rows.global.l1_hit_pct : 0}} percent of the simple version's loads.

With 8 threads per block, the puzzle's value, the tile version took {{pool.series.tile_8.value / pool.series.tile_256.value : 1}} times as long and the global version {{pool.series.global_8.value / pool.series.global_256.value : 1}} times. Such small blocks are slow, as in puzzle 6.

This puzzle teaches the halo pattern, not a speed-up. Puzzle 16 measures what a tile gains for matrix multiply.

## The code you need

```cuda compile
__global__ void pool3(float* out, const float* a, int size) {
    __shared__ float tile[TPB + 2];        // 2 halo slots, then TPB own slots
    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;   // first element of this block
    int i = start + t;
    // 1. every thread: tile[t + 2] = a[i], or 0 if i >= size
    // 2. threads with t < 2: tile[t] = a[start - 2 + t], or 0 if that index is negative
    __syncthreads();                       // outside every if
    // 3. if (i < size): out[i] = tile[t] + tile[t + 1] + tile[t + 2]
}
```

Slot `s` of the tile holds `a[start - 2 + s]`. Guard the loads and the stores, never the barrier.

## Your task

Implement `pool3(float* out, const float* a, int size)` so that `out[i] = a[i-2] + a[i-1] + a[i]`. A term with a negative index counts as 0.

- `TPB` is 8. The harness defines it, so do not define it again. The launch is `<<<ceil(size / TPB), TPB>>>`, and the last block may be partial.
- The inputs are whole numbers from -9 to 9, so the sums are exact and the checker compares them exactly.
- Your source must contain `__shared__` and `__syncthreads()`.
- Tests: `size` 8 (one block, only the halo before the array), 20 (three blocks, the last partial) and 10000.
- The checker also runs [[compute-sanitizer]] with its memory, [[race condition|race]] and barrier checks. A clean report is worth 30 of the 100 points.

## Common mistakes

- **No halo.** The test with `size` 8 passes and the others fail: "out[8] expected 8 but got 5". Only blocks after the first are wrong.
- **Reading `a[start - 2 + t]` for block 0.** The index is negative. The test with `size` 10000 failed, and the memory check reported "Invalid __global__ read" by thread (0,0,0).
- **The barrier in the wrong place.** With `__syncthreads()` before the tile was filled, every test passed, because 8 threads form one [[warp]]. The race check still reported 8 hazards and the sanitizer points were lost.

:::details Going deeper
A tile of `T` outputs needs `T + 2` loaded values. With 8 threads per block that is 1.25 loads per output. With 256 it is about 1.01.

Larger tiles hide the halo better.

In two dimensions, such as an image blur, the halo is a frame around the tile, and the corners need care.
:::
