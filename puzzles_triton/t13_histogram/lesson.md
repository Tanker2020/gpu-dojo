# Puzzle T13: Histogram

## What you will be able to do

Count 256 bins with atomics, and remove their contention with a private count for all bins in each program.

## See it

A **histogram** counts how often each byte value occurs: 256 bins, one for 0 to 255.

For one byte `x`, the update is `bins[x] += 1`: a read, an add and a write. Interleaved programs lose an update. Each number in an order names the program that takes its next step.

```viz
{"type": "race", "title": "Two programs add 1 to the same bin, with plain steps", "vars": {"bin": 7},
 "threads": [{"name": "program A", "steps": [{"text": "v = tl.load(bins_ptr + 7)", "do": "v = bin"}, {"text": "tl.store(bins_ptr + 7, v + 1)", "do": "bin = v + 1"}]},
             {"name": "program B", "steps": [{"text": "v = tl.load(bins_ptr + 7)", "do": "v = bin"}, {"text": "tl.store(bins_ptr + 7, v + 1)", "do": "bin = v + 1"}]}],
 "orders": [{"name": "A finishes, then B", "order": [0, 0, 1, 1]}, {"name": "both read first", "order": [0, 1, 0, 1]}],
 "check": {"expr": "bin == 9", "good": "both increments counted: 7 became 9.", "bad": "one increment was lost: 7 became 8."}}
```

An [[atomic operation|atomic]] makes the three steps one. `tl.atomic_add(bins_ptr + 7, 1)` cannot be interleaved with another program's update.

```viz
{"type": "race", "title": "Two programs add 1 with tl.atomic_add", "vars": {"bin": 7},
 "threads": [{"name": "program A", "steps": [{"text": "tl.atomic_add(bins_ptr + 7, 1)", "do": "bin = bin + 1"}]},
             {"name": "program B", "steps": [{"text": "tl.atomic_add(bins_ptr + 7, 1)", "do": "bin = bin + 1"}]}],
 "orders": [{"name": "A, then B", "order": [0, 1]}, {"name": "B, then A", "order": [1, 0]}],
 "check": {"expr": "bin == 9", "good": "both increments counted, in either order.", "bad": "an increment was lost."}}
```

## The idea

The [[race condition|race]] is real. Two [[lane|lanes]] of a program, or two programs, can read a bin before either writes it back. A race shows up only as a wrong count: Triton has no race checker.

`tl.atomic_add` fixes the count but not the speed: updates to one address wait for each other. That waiting is [[contention]].

Measured on the {{times.machine.gpu}} over {{times.n}} bytes, one atomic per byte took {{times.series.naive_uniform.value : 2}} ms on uniform bytes. It took {{times.series.naive_skewed.value : 2}} ms when nine of ten bytes were 77.

**Privatization** gives each program its own count for all 256 bins. It compares its bytes with the 256 bin numbers and adds up the matches. One atomic per bin merges the counts: 256 per program, not one per byte.

```viz
{"type": "chart-measured", "title": "Histogram: one atomic per byte against a private count", "data": "times", "series": ["naive_uniform", "naive_skewed", "private256_uniform", "private256_skewed"], "relativeTo": "private256_uniform"}
```

The private [[kernel]] took {{times.series.private256_uniform.value : 2}} ms on uniform bytes and {{times.series.private256_skewed.value : 2}} ms on the skewed input, so its atomics no longer depend on the input. [[block|Blocks]] of 64, 128 and 256 took {{blocks.series.private64_uniform.value : 2}}, {{blocks.series.private128_uniform.value : 2}} and {{blocks.series.private256_uniform.value : 2}} ms on uniform bytes; the pick is 256. A block here is BLOCK_SIZE element slots, not [[thread|threads]]: 256 means 256 bytes for each program.

## The code you need

```python compile
@triton.jit
def histogram_kernel(bins_ptr, data_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 1. offsets = the program number times BLOCK_SIZE, plus tl.arange
    # 2. mask = offsets < n
    # 3. values = one masked load of the bytes, with other=0
    # 4. onehot = values compared with tl.arange(0, 256), masked, as int32
    # 5. counts = tl.sum(onehot, axis=0), then one atomic add per bin
    pass


def histogram(bins, data, size):
    # 6. BLOCK_SIZE = 256, round the grid up, and launch
    pass
```

- `values[:, None] == all_bins[None, :]` builds a BLOCK_SIZE x 256 [[tile]] of True and False. Rows are lanes; `mask[:, None]` clears the tail rows.
- `tl.sum(onehot, axis=0)` adds down the 256 columns and leaves one count per bin.
- `tl.atomic_add(bins_ptr + all_bins, counts)` updates all 256 bins with one call. Every write to `bins` must be an atomic, so a plain `tl.store` to `bins` is refused.
- Cast the tile with `.to(tl.int32)` to match the 32-bit bins.
- The tail lanes load `other=0`; without `mask[:, None]` they would add to bin 0 and inflate its count.
- Launch with `histogram_kernel[(triton.cdiv(size, BLOCK_SIZE),)](bins, data, size, BLOCK_SIZE=BLOCK_SIZE)`. `histogram` returns nothing: `bins` is updated in place.

## Your task

Write `histogram_kernel` and `histogram(bins, data, size)`.

- `bins` holds 256 unsigned ints and is zeroed before the launch. `data` holds `size` bytes, each from 0 to 255.
- Tests use size 100 (8 points), 100000 uniform (10), 100000 skewed (10) and 300001 (7). Two more use 1 << 26, uniform (7) and skewed (8); the counts are whole, so they are compared exactly.
- The rules forbid `tl.histogram` and require `tl.atomic_add` for every write to `bins`. Every `tl.load` and `tl.store` needs a [[mask]], and every masked load needs `other=`.
- The two 1 << 26 runs are the perf measurement. Each is scored against the reference on the same input, and the two fractions are averaged; 30 points at the reference time, less if slower.
- Tests are 50 points, the memory check 20 and perf 30.
- The memory check fills a [[guard zone]] around every buffer, reads it again, and checks the inputs unchanged; it also reports illegal-address errors.
- It does not cover [[out of bounds|out-of-bounds]] reads, small overruns inside allocator blocks, or writes that land beyond a [[guard zone]], skipping over it. It cannot see [[race condition|races]].

## Common mistakes

- **A plain load, add and store instead of an atomic.** The checker said "{{checks.runs.load_store_race.message}}" ({{checks.runs.load_store_race.verdict}}).
- **The wrong bin index.** Halving the value makes neighbours share a bin. The checker said "{{checks.runs.wrong_bin.message}}" ({{checks.runs.wrong_bin.verdict}}).
- **torch.bincount after the kernel.** The checker refuses the code: "{{checks.runs.torch_cheat.message}}" It gave {{checks.runs.torch_cheat.verdict}}.

:::details The same thing in CUDA
[CUDA Puzzle 21](#/puzzles/p21_histogram) builds the same [[histogram]] from 256 bins of bytes. Its reference gives each [[block]] a private copy in [[shared memory]]. It zeroes 256 counters, counts into them with shared-memory atomics, then adds its copy to `bins` once.

That removes the [[contention]].

This Triton [[kernel]] keeps its private count in a [[tile]], and `tl.sum` adds the one-hot comparison down the columns. `tl.histogram` would build that count for you, and this puzzle forbids it so that you write the comparison and the atomic merge yourself.

The 256 counters are only {{times.series.private256_uniform.gbps}} GB/s of input: the atomics, not the reads, set the time.
:::
