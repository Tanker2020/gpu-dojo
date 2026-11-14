# Puzzle 10: Dot Product

## What you will be able to do

Add many numbers into one with a tree of threads, and place the barrier where every thread reaches it.

## See it

A **reduction** combines many values into one. The [[dot product]] of two lists is a reduction: multiply the pairs, then add all the products.

One [[thread]] can add 256 numbers only one after another. Many threads can do it in rounds.

In each round, half of the threads each add one pair. This is a **tree reduction**.

```viz
{"type": "scan-tree", "title": "Eight threads add five products in three rounds", "mode": "reduce", "a": [3, 1, 4, 1, 5], "b": [2, 7, 1, 8, 2], "slots": 8}
```

Step through it. Slots 5 to 7 have no data, so their threads store 0, which changes nothing when added. Each round halves the number of threads that work.

## The idea

Each thread keeps one value in its own slot of [[shared memory]]. In each round, thread `t` adds the slot `stride` places to its right into its own slot.

The **stride** is the distance between the two slots. It starts at half the [[block]] size and halves every round.

For 256 threads the strides are 128, 64, and so on down to 1. That is 8 rounds.

A plain loop needs 255 additions in a row. The tree does the same 255 additions in 8 rounds.

Measured on the {{reduce.machine.gpu}}, one block of 256 threads needed {{reduce.series.tree.value : 0}} [[clock cycle|clock cycles]] for the whole [[kernel]] body. One thread adding the same 256 products took {{reduce.series.serial.value : 0}}, which is {{reduce.series.serial.value / reduce.series.tree.value : 1}} times as many.

```viz
{"type": "chart-measured", "title": "Adding 256 products", "data": "reduce", "relativeTo": "tree"}
```

The tree needs 9 [[barrier|barriers]] and is still faster. Every round reads slots that the round before wrote.

So the loop ends each round with a barrier, and one more barrier comes after the products are stored.

**Guard the work, not the barrier.** Put the `if` around the addition, never around `__syncthreads()`.

CUDA requires every thread of the block to reach a barrier.

## The code you need

```cuda compile
__global__ void dot(float* out, const float* a, const float* b, int size) {
    __shared__ float partial[TPB];     // one slot per thread
    int t = threadIdx.x;
    // 1. partial[t] = a[t] * b[t], or 0.0f if t >= size
    __syncthreads();                   // all products are stored
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        // 2. if (t < stride): partial[t] += partial[t + stride]
        __syncthreads();               // outside the if
    }
    if (t == 0) out[0] = partial[0];   // slot 0 holds the total
}
```

`TPB` is the number of threads per block. The harness defines it as 256, because the size of a `__shared__` array must be known at compile time.

`size` can be smaller than 256, but the tree always adds all 256 slots. A thread without data must store 0.

## Your task

Implement `dot(float* out, const float* a, const float* b, int size)` so that `out[0]` is the sum of `a[i] * b[i]` for `i < size`.

- The launch is `<<<1, TPB>>>`: one block of 256 threads, and `size` is at most 256.
- The inputs are whole numbers from -9 to 9, so every sum is exact in any order.
- Your source must contain `__shared__` and `__syncthreads()`. [[atomic operation|Atomics]] are not allowed.
- Tests: `size` 8 (30 points), 200 (35) and 256 (35).
- The checker also runs [[compute-sanitizer]] with its [[race condition|race]] and barrier checks. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **No barrier in the loop.** All tests fail: "out[0] expected -88 but got -40". The race check reports a "Potential WAR hazard" or a "Potential RAW hazard" at `__shared__`.
- **No barrier after the products are stored.** The test with `size` 8 passes, and the other two fail: "out[0] expected 528 but got 4". A race can pass the tests by luck, so watch the race check.
- **Bugs the tests cannot see:** three versions passed all {{checks.rows.divergent_barrier.tests_total}} tests and all three sanitizer tools on the {{checks.machine.gpu}}: one with a barrier inside the `if`, one where threads without data store nothing, and one with a first stride of 256. The first is undefined in CUDA. The others read shared memory that you never wrote.

:::details Going deeper
In the last six rounds, the strides are 32 or less, so at most one [[warp]] still works. A barrier for the whole block is more than they need. Puzzle 17 replaces these rounds with [[shuffle|shuffles]] inside the warp.

A real reduction also lets each thread add many numbers before the tree starts. Puzzle 14 does that.

Floating-point addition depends on the order. The tree adds in a different order from a loop, so the last digits can differ for other data. The tests use whole numbers to avoid this.
:::
