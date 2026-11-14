# Puzzle 21: Histogram

## What you will be able to do

Count values with atomics, and say why many threads updating one counter is slow and how a private copy per block fixes it.

## See it

A **histogram** counts how often each value occurs. Here the data are bytes, so there are 256 bins. For each byte `x`, a [[thread]] must do `bins[x] += 1`.

That is three steps: read the counter, add one, write it back. Two threads that interleave the steps lose an update. Run the steps in different orders.

```viz
{"type": "race", "title": "Two threads add 1 to the same bin, with plain steps", "vars": {"bin": 7},
 "threads": [{"name": "thread A", "steps": [{"text": "a = bins[x]", "do": "a = bin"}, {"text": "bins[x] = a + 1", "do": "bin = a + 1"}]},
             {"name": "thread B", "steps": [{"text": "b = bins[x]", "do": "b = bin"}, {"text": "bins[x] = b + 1", "do": "bin = b + 1"}]}],
 "orders": [{"name": "A finishes, then B", "order": [0, 0, 1, 1]}, {"name": "both read first", "order": [0, 1, 0, 1]}],
 "check": {"expr": "bin == 9", "good": "both increments counted: 7 became 9.", "bad": "one increment was lost: 7 became 8."}}
```

An [[atomic operation|atomic]] makes the three steps one step. `atomicAdd(&bins[x], 1u)` cannot be interleaved with another thread's update.

```viz
{"type": "race", "title": "Two threads add 1 to the same bin, with atomicAdd", "vars": {"bin": 7},
 "threads": [{"name": "thread A", "steps": [{"text": "atomicAdd(&bins[x], 1)", "do": "bin = bin + 1"}]},
             {"name": "thread B", "steps": [{"text": "atomicAdd(&bins[x], 1)", "do": "bin = bin + 1"}]}],
 "orders": [{"name": "A, then B", "order": [0, 1]}, {"name": "B, then A", "order": [1, 0]}],
 "check": {"expr": "bin == 9", "good": "both increments counted, in either order.", "bad": "an increment was lost."}}
```

## The idea

The [[race condition|race]] is real. Without atomics the 64 MiB test counted only {{lost.series.global_uniform.counted : 0}} of {{lost.n : 0}} bytes in [[global memory]] on the {{lost.machine.gpu}}: {{lost.series.global_uniform.lost_pct : 1}} percent were lost. With a plain increment on a private copy in [[shared memory]], {{lost.series.shared_uniform.lost_pct : 1}} percent were lost for random bytes and {{lost.series.shared_skewed.lost_pct : 1}} percent when 90 percent of the bytes were the same.

Atomics fix the count but not the speed. Updates to one address happen one after another, and that waiting is **contention**. Here the same bytes were reduced to k different values:

```viz
{"type": "chart-measured", "title": "Naive histogram: time by number of different values", "data": "contention", "series": ["naive_1", "naive_2", "naive_4", "naive_16", "naive_64", "naive_256"]}
```

The slowest cases are 1 and 2 values, at {{contention.series.naive_1.value : 1}} ms. The fastest is 16 values, at {{contention.series.naive_16.value : 1}} ms. The curve is not a straight line, and the dip at 16 was not investigated.

**Privatization** gives each [[block]] its own copy of the histogram in [[shared memory]]. Threads count into it, and the block adds its copy to `bins` once at the end. Nsight Compute counted the atomic instructions on uniform bytes:

- The naive [[kernel]] issued {{profile.rows.naive.global_requests : 0}} warp-wide atomic instructions on global memory.
- The private kernel issued {{profile.rows.private.global_requests : 0}} on global memory and {{profile.rows.private.shared_atomics : 0}} on shared memory.

```viz
{"type": "chart-measured", "title": "Histogram of 64 MiB of bytes", "data": "times", "series": ["naive_uniform", "naive_skewed", "private_uniform", "private_skewed"], "relativeTo": "private_uniform"}
```

The private kernel took the same time on both inputs. The naive kernel took {{times.series.naive_skewed.value / times.series.naive_uniform.value : 1}} times as long on the skewed input. Loading 4 bytes per thread instead of 1 cut the private kernel from {{times.series.private_uniform.value : 2}} to {{times.series.u32_uniform.value : 2}} ms.

## The code you need

```cuda compile
__global__ void skeleton(unsigned int* bins, const unsigned char* data, int size) {
    __shared__ unsigned int local[256];   // one private histogram per block
    int t = threadIdx.x;
    local[t] = 0;                         // 256 threads, 256 bins: one each
    __syncthreads();                      // zeroing finishes before anyone counts
    // 1. grid-stride loop over data: atomicAdd(&local[data[i]], 1u)
    __syncthreads();                      // counting finishes before anyone merges
    // 2. merge: atomicAdd(&bins[t], local[t])
}
```

A `unsigned char` is a number from 0 to 255, so `data[i]` is a valid index. Each block does at most 256 global atomics in the merge.

## Your task

Implement `histogram(unsigned int* bins, const unsigned char* data, int size)`. `bins` has 256 entries, all 0 at the start. Add to it.

- The launch has 256 threads per block and `min(ceil(size / 256), 512)` blocks, so the loop must [[stride]].
- Your source must use `__shared__` and `atomicAdd`.
- Tests: `size` 100 (15 points), 100000 uniform (20), 100000 with 90 percent of the bytes equal to 77 (20), 300000 (25), and two timed runs of 67108864 bytes, uniform and skewed (10 each). The checker compares all 256 bins and their total.
- [[compute-sanitizer]] runs the memory, race and [[barrier]] checks. A clean report is worth 20 of 100 points.
- The timing score averages the two timed runs. Gold is within 15 percent of the reference.

## Common mistakes

- **A plain increment on the private copy.** Counts are lost, so the total is below "expected 100000", by a different amount in each run. The single-block test with 100 bytes fails too.
- **No [[barrier]] between counting and merging.** The totals are short of "expected 100000", and the [[race condition|race]] check still reported nothing.
- **No barrier after zeroing.** This passed every test and every sanitizer check, but a thread can count into a bin before another thread zeroes it.

:::details Going deeper
A private copy for 65536 bins does not fit. nvcc stopped with "{{bigbins.message}}", and 0xc000 bytes is 48 KiB. Then each [[warp]] can keep a copy of only the busy bins, or the data are sorted first.

One warp-wide atomic instruction updates up to 32 addresses at once, which is why the counts above are per warp, not per byte.
:::
