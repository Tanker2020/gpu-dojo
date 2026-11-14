# Puzzle 06: Blocks

## What you will be able to do

Cover an array of any size with many [[blocks]], and compute the position of each thread among all threads.

## See it

One [[block]] holds at most {{device.max_threads_per_block}} [[threads]]. A large array needs many blocks. All the blocks of one launch together are called a **grid**.

A thread knows two numbers: its block's number and its own number inside the block. From them it computes its **global index**: its place among all threads of the launch.

```viz
{"type": "thread-grid", "title": "Cover {elements} elements with {blocks} blocks of {blockSize} threads", "threads": 9, "blockSize": 4, "controls": ["blockSize", "threads"]}
```

Select a thread and read the arithmetic. Move the block size slider.

The launch is rounded up to whole blocks, so the last block usually has threads with no element. They are hatched.

## The idea

Block `b` skips the `b * blockDim.x` elements that earlier blocks handle. Then the thread adds its own number: `i = blockIdx.x * blockDim.x + threadIdx.x`.

The number of blocks is the array size divided by the block size, rounded up: `(size + tpb - 1) / tpb`, where `tpb` is threads per block. The spare threads need the [[guard]] from puzzle 3.

The GPU may run blocks in any order, or at the same time. A block must never wait for another block's result.

**How big should a block be?** Measured on the {{blocksize_1m.machine.gpu}}, over {{blocksize_1m.n / 1000000 : 0}} million elements, the time of this puzzle's [[kernel]] depends on it.

```viz
{"type": "chart-measured", "title": "The same kernel, six block sizes (1 million elements)", "data": "blocksize_1m", "relativeTo": "n20_t256"}
```

With 32 threads per block the kernel took {{blocksize_1m.series.n20_t32.value / blocksize_1m.series.n20_t256.value : 1}} times as long as with 256.

Part of the reason: a [[streaming multiprocessor]] holds only a limited number of blocks at once. With 32 threads per block it held {{blocksize_1m.series.n20_t32.resident_threads_per_sm : 0}} threads. With 256 it held {{blocksize_1m.series.n20_t256.resident_threads_per_sm : 0}}.

At {{blocksize_16m.n / 1000000 : 1}} million elements each array is larger than the [[L2 cache]] ({{device.l2_bytes / 1048576 : 0}} MiB), so the kernel is [[memory-bound]]. From 64 to 1024 threads per block the time stayed between {{blocksize_16m.series.n24_t128.value : 3}} and {{blocksize_16m.series.n24_t1024.value : 3}} ms.

In both measurements 256 and 512 were among the fastest, so 256 is a good first choice. The best value still depends on the kernel.

## The code you need

```cuda compile
__global__ void add_ten_blocks(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        // read a[i], write out[i]
    }
}
```

The launch rounds the grid up:

```cuda
int tpb = 256;
int blocks = (size + tpb - 1) / tpb;
add_ten_blocks<<<blocks, tpb>>>(d_out, d_a, size);
```

Read the block size from `blockDim.x`, never from a constant. In this puzzle it changes from test to test.

## Your task

Implement `add_ten_blocks(float* out, const float* a, int size)` so that `out[i] = a[i] + 10` for every `i` from 0 to `size - 1`.

- Both arrays hold `size` floats. The input `a` is 0, 1, 2, and so on.
- The launch is `<<<ceil(size / tpb), tpb>>>`, and `tpb` differs per test:

| size | threads per block | blocks |
|---|---|---|
| 9 | 4 | 3 |
| 1000 | 128 | 8 |
| 1048576 | 256 | 4096 |

- A test fails if the known pattern that the harness puts after `out` was changed. The checker also runs [[compute-sanitizer]], worth 30 of the 100 points.

## Common mistakes

- **Using only `threadIdx.x`.** Every block writes the same first elements. For `size` 9 the checker said "5 of 9 values are wrong".
- **Writing 256 instead of `blockDim.x`.** The last test passes by luck, and the others fail. For `size` 1000 the checker said "488 of 1000 values are wrong".
- **No guard.** The spare threads of the last block write [[out of bounds]]. The first two tests failed with "Out-of-bounds write".

:::details Going deeper
A grid can have more blocks than you want to launch for a huge array. Puzzle 18 loops inside each thread so that a fixed number of threads covers any size.

The {{device.machine.gpu}} has {{device.sms}} streaming multiprocessors. Each one runs the blocks it is given. When a launch has more blocks than fit at once, the rest wait their turn.
:::
