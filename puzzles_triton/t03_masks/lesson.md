# Puzzle T03: Masks

## What you will be able to do

Handle an array whose length is not a whole number of blocks, with a mask on `tl.load` and `tl.store`.

## See it

You choose the [[block]] size, and the array length is often not a multiple of it. The last [[program]] then has [[lane|lanes]] past the end of the array. They still run your code.

```viz
{"type": "thread-grid", "title": "{elements} elements, {blocks} programs of {blockSize} lanes", "threads": 10, "blockSize": 8, "values": [3, 8, 1, 6, 2, 9, 4, 7, 5, 0], "op": "x + 10", "guardToggle": true}
```

Switch the [[mask]] off. Lanes 2 to 7 of program 1 now write after the end of `out`. Switch it on and they do nothing.

## The idea

An access is **out of bounds** when its [[offsets|offset]] lies outside the array. Triton does not stop it and does not report it. The write lands in whatever memory is next to your array.

This is what happened when a [[kernel]] with no mask ran on `n` elements with `BLOCK_SIZE` 1024. There was no error, and the first `n` results were right. On the {{overrun.machine.gpu}}, `n` = {{overrun.rows.n1000.n : 0}} left {{overrun.rows.n1000.lanes_past_end : 0}} lanes past the end, and they overwrote the memory after `out`. For `n` = {{overrun.rows.n5.n : 0}} that was {{overrun.rows.n5.lanes_past_end : 0}} lanes.

The checker finds a write like this with a [[guard zone]]: extra memory around `out`, filled with a known pattern, that it looks at after the kernel ran. It does not find a read past the end, because a read changes nothing in memory.

[[compute-sanitizer]] does not help here. Run on the same program with PyTorch's default memory allocator, it reported {{sanitizer.default : 0}} errors. So Triton's checks are partial, and this lesson says which part.

The fix is a **mask**: one True or False for each lane. `tl.load` and `tl.store` skip the lanes where it is False.

A mask costs almost nothing. Over {{mask_cost.n / 1000000 : 0}} million elements, the kernel with the mask took {{mask_cost.series.masked.value : 3}} ms and the one without took {{mask_cost.series.unmasked.value : 3}} ms.

```viz
{"type": "chart-measured", "title": "The same kernel with and without the mask", "data": "mask_cost"}
```

## The code you need

```python compile
@triton.jit
def add_ten_masked_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n        # one True or False for each lane
    x = tl.load(a_ptr + offsets, mask=mask)
    # now store x + 10.0 with the same mask


def add_ten_masked(out, a, n):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    add_ten_masked_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
```

- `offsets < n` compares every offset with `n` and gives a mask. A lane is valid exactly when its offset is below `n`.
- `tl.load(ptr + offsets, mask=mask, other=0.0)` reads only the valid lanes. `other` is the value the skipped lanes get.
- `tl.store(ptr + offsets, values, mask=mask)` writes only the valid lanes.
- The [[grid]] must round up, or the last partial block is never started: `triton.cdiv(n, BLOCK_SIZE)`.
- `BLOCK_SIZE` must be a power of 2, and it changes the speed. 1024 is a good value.

## Your task

Write `add_ten_masked_kernel` and `add_ten_masked(out, a, n)` so that `out[i] = a[i] + 10` for every `i` from 0 to `n - 1`.

- The arrays `a` and `out` hold exactly `n` float32 values. The input `a` is 1, 2, 3, and so on.
- The tests use `n` = 5, 1000, 100003 and 33554437. None is a multiple of a usual `BLOCK_SIZE`.
- The last test is timed against the reference solution on the same GPU. Perf is worth 30 points and the guard zone 20.
- The checker reads your code: every `tl.load` and `tl.store` must pass a mask. Without this rule a load past the end could not be found at all.
- Not checked in Triton: reads past the end that a wrong mask lets through, and [[race condition|data races]].

## Common mistakes

- **No mask on the store.** The checker said "Out-of-bounds write!" and gave the verdict Memory Error, although the first `n` values were right.
- **Rounding the grid down.** With `n // BLOCK_SIZE`, `n` = 5 starts no program. The checker said "5 of 5 values are wrong".
- **A mask on the store but not on the load.** The answers are right and the guard zone is clean. The checker still failed the rule "Every tl.load and tl.store in the kernel has a mask".

:::details The same thing in CUDA
[CUDA Puzzle 03](#/puzzles/p03_guards) uses a guard: an `if` in each [[thread]].

```cuda compile
__global__ void add_ten_guarded(float* out, const float* a, int size) {
    int i = threadIdx.x;
    if (i < size) out[i] = a[i] + 10.0f;
}
```

A Triton mask is a value for the whole block, not an `if`. In CUDA, compute-sanitizer names the thread that went too far. In Triton it did not see these overruns.
:::
