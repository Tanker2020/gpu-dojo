# Puzzle T06: Block size

## What you will be able to do

Choose `BLOCK_SIZE` from a measured curve, and write the launch that goes with it.

## See it

A [[program]] handles a [[block]] of `BLOCK_SIZE` elements. Triton runs that program on {{blocks.series.b1024.threads}} [[thread|threads]] in {{blocks.series.b1024.num_warps}} [[warp|warps]] at every block size here. The block is shared out over those threads.

Here `block` means the elements one program handles, not a CUDA thread block.

```viz
{"type": "thread-grid", "title": "{elements} elements, {blocks} programs of {blockSize} elements", "threads": 16, "blockSize": 8, "values": [3, 8, 1, 6, 2, 9, 4, 7, 5, 0, 6, 2, 8, 1, 9, 4], "op": "x * 2.5 - 1", "controls": ["blockSize"]}
```

Move the slider. The picture uses 16 threads for readability; the measured [[kernel]] uses 128. Small blocks leave many [[thread|threads]] idle; large blocks give each thread many values.

## The idea

`BLOCK_SIZE` sets the work in one program; it changes two things in opposite directions.

Below the thread count, many threads sit idle. At `BLOCK_SIZE` 8 a program has 8 values for its 128 threads, and the GPU starts one program for every 8 elements. The time is {{blocks.series.b8.value : 3}} ms.

Tiny blocks multiply the number of programs. Each program costs scheduling work even when most threads are idle.

Very large blocks do not fit the [[register|registers]]. At `BLOCK_SIZE` 16384 each thread holds {{blocks.series.b16384.per_thread : 0}} values; the compiler used {{blocks.series.b16384.n_regs}} registers and spilled {{blocks.series.b16384.n_spills}}. The spills are small, and the time is still near the 1024 time.

A spill moves a value from registers to slower local memory. `n_regs` is registers per thread; `n_spills` counts spilled values.

At `BLOCK_SIZE` 32768 each thread holds {{blocks.series.b32768.per_thread : 0}} values, and the compiler spilled {{blocks.series.b32768.n_spills}}. The time rose to {{blocks.series.b32768.value : 3}} ms.

Between those ends the curve is flat. From `BLOCK_SIZE` 128 to 16384 every measured time is within {{blocks.series.b16384.value / blocks.series.b1024.value : 2}} times the {{blocks.series.b1024.value : 3}} ms at 1024. Measured on the {{blocks.machine.gpu}} over {{blocks.n / 1000000 : 1}} million elements.

```viz
{"type": "chart-measured", "title": "The same kernel at several block sizes", "data": "blocks", "series": ["b8", "b16", "b32", "b64", "b128", "b256", "b512", "b1024", "b2048", "b4096", "b8192", "b16384", "b32768", "b65536"], "relativeTo": "b1024"}
```

Read the chart from the ends to the middle. The bad choices are far from 1.00 and the good ones sit near it. Pick a value in the middle of the flat part; small compiler or GPU changes are unlikely to move you off it.

## The code you need

```python compile
@triton.jit
def scale_shift_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 1. the program id
    # 2. this program's element offsets
    # 3. keep the offsets below n in the mask
    # 4. load at offsets with the mask, compute x * 2.5 - 1.0, store with the same mask
    pass


def scale_shift(out, a, n):
    # 5. choose BLOCK_SIZE from the chart (a power of two)
    # 6. grid = (triton.cdiv(n, BLOCK_SIZE),)
    # 7. scale_shift_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
    pass
```

- `BLOCK_SIZE` must be a power of 2, because Triton block shapes must be; `tl.arange` requires one. The value 1 counts but is too small.
- `triton.cdiv(n, BLOCK_SIZE)` rounds the division up, so the last partial block is started. The [[grid]] is a one-element tuple.
- The [[mask]] `offsets < n` keeps the last block inside the array.
- The launch is the same for every [[block]] size. Only the [[grid]] size and the mask values change.
- Leave `num_warps` at its default of 4 warps (128 threads); the measured curve uses it.

## Your task

Write `scale_shift_kernel` and `scale_shift(out, a, n)` so that `out[i] = a[i] * 2.5 - 1.0`.

- The arrays `a` and `out` hold `n` float32 values. The tests use `n` = 1, 5, 1024, 100003 and 33554437. The last one is timed.
- You choose `BLOCK_SIZE`. At most 1.15 times the reference time is gold; the reference is the puzzle's solution, timed the same way on the same GPU.
- Tests are 50 of the 100 points, the memory check 20 and perf 30.
- Every `tl.load` and `tl.store` needs a [[mask]], and the launch function may not call torch at all.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **`BLOCK_SIZE` 8.** The answer is right, so it was accepted. It called the tier {{checks.runs.block_eight.tier}} and gave {{checks.runs.block_eight.score}} of 100 points, with {{blocks.series.b8.value : 3}} ms against {{blocks.series.b1024.value : 3}} ms.
- **`BLOCK_SIZE` 65536.** The same: accepted, tier {{checks.runs.block_65536.tier}}, {{checks.runs.block_65536.score}} points, and {{blocks.series.b65536.value : 3}} ms.
- **Rounding the grid down.** With `n // BLOCK_SIZE` no program runs for `n` = 1 and `BLOCK_SIZE` 1024. The checker said "out: 1 of 1 values are wrong" and gave Wrong Answer; 3.39615e+38 is leftover memory, never written.

:::details The same thing in CUDA
[CUDA Puzzle 06](#/puzzles/p06_blocks) picks the number of blocks in the launch.

```cuda compile
__global__ void scale_shift(float* out, const float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * 2.5f - 1.0f;
}
```

In CUDA you choose the threads in a block, as `TPB` (threads per block) in `scale_shift<<<blocks, TPB>>>(out, a, n)`. Triton chooses the threads: for this [[kernel]] it used {{blocks.series.b1024.threads}} threads at every block size in the chart. You choose the elements per program instead.
:::
