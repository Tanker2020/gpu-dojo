# Puzzle 19: Filter

## What you will be able to do

Pack the numbers that pass a test into a dense array in parallel, with a warp vote and few atomic updates.

## See it

**Stream compaction** copies only the elements that pass a test into a dense output array. Each kept element needs its own output slot. A [[thread]] cannot know how many kept elements come before it.

A **ballot** gives every [[lane]] of a [[warp]] the same 32-bit number. Bit L of that number is the yes or no vote of lane L. The number of 1 bits, the **popcount**, says how many lanes voted yes.

```viz
{"type": "warp-compact", "title": "Warps keep their positive numbers and pack them", "values": [-8, 7, -6, 7, -3, 3, 2, 7, 0, 9, -5, -1, -6, -1, 4, 1, -1, -6, 1, 0, -9, 9, -3, -7, -3, -6, 8, 5, 3, -7, -6, 4, -9, -6, 9, 4, 3, 5, 0, 9, 7, -4, 4, -2, 8, 9, -6, -3, 3, -3, -5, -5, 6, -6, 8, 5, -9, 5, 6, -6, 7, 6, 7, 6], "controls": ["level", "first"]}
```

Step through it. A lane's **rank** is the number of kept lanes below it. Its slot is the base of its warp plus its rank. The warp that reaches the counter first gets the first slots.

## The idea

The base of a warp is the value of a shared counter before the warp adds its count. Reading and adding must be one step, so the counter uses an [[atomic operation|atomic]] add, which returns the old value.

Slots can be reserved per element, per warp or per [[block]]. The block version stores the 8 warp counts in [[shared memory]], and one thread turns them into offsets.

Measured on the {{variants.machine.gpu}}, with {{variants.n / 1000000 : 1}} million floats of which {{variants.kept / 1000000 : 1}} million are positive:

```viz
{"type": "chart-measured", "title": "Time to filter the array", "data": "variants", "relativeTo": "block"}
```

The naive [[kernel]] has one `atomicAdd` per kept element. Nsight Compute counted {{variants.series.elem.atomic_requests : 0}} warp-wide atomic instructions for it, as for the hand-written warp version. The compiler had already merged the atomics of each warp. The block version needed {{variants.series.block.atomic_requests : 0}} and ran {{variants.series.warp.value / variants.series.block.value : 1}} times as fast.

The output is not in input order. Within a warp the order is kept. Between blocks it is not: in the block version {{order.series.block.backwards : 0}} of {{order.pairs : 0}} neighbouring output pairs went backwards in the input, and none lay within one block.

## The code you need

```cuda compile
__global__ void calls(int* count, float v, int lane) {
    bool keep = v > 0.0f;
    unsigned mask = __ballot_sync(0xffffffffu, keep);    // bit L = the vote of lane L
    int total = __popc(mask);                            // lanes that keep
    int rank = __popc(mask & ((1u << lane) - 1u));       // kept lanes below this one
    int leader = __ffs(mask) - 1;                        // lowest kept lane; -1 if none
    int base = 0;
    if (lane == leader) base = atomicAdd(count, total);  // returns the old value
    base = __shfl_sync(0xffffffffu, base, leader);       // all lanes read the leader's base
    // slot of a kept lane = base + rank; for one atomic per block see the next paragraph
    // (the whole block must reach __syncthreads(): no early return; skipping an atomic of 0 is optional)
}
```

`(1u << lane) - 1u` has a 1 in every bit below `lane`. Every lane must reach each `_sync` call, so threads past the end of the array vote "no" and stay. Branch on `mask != 0`, which is the same in all 32 lanes, not on `keep`.

For one atomic per block, lane 0 of each warp stores its `total` in a `__shared__` array, then a [[barrier]]. Thread 0 turns the counts into offsets, does one `atomicAdd`, and stores the base in shared memory. A second barrier follows.

## Your task

Implement `filter_positive(float* out, int* count, const float* a, int size)`: write every `a[i] > 0` into `out`, packed from index 0 in any order, and leave their number in `*count`.

- `*count` is 0 at the start. `out` has room for `size` floats. The launch has 256 threads per block and `ceil(size / 256)` blocks.
- The inputs are random floats from -1 to 1. Your source must use `__ballot_sync`.
- The checker sorts `out[0 .. *count)` and compares it, and `*count`, with the expected values.
- Tests: `size` 10 (20 points), 1000 (30), 5000 (20), 1048576 (15) and 16777216 (15; also timed).
- [[compute-sanitizer]] runs the memory, [[race condition|race]] and barrier checks. A clean report is worth 20 of 100 points.
- Gold is within 15 percent of the reference time. The warp-level version took {{checks.rows.warp_level.perf.0.ms / checks.rows.warp_level.perf.0.reference_ms : 2}} times the reference time, which earned {{checks.rows.warp_level.perf.0.tier}}.

## Common mistakes

- **A rank that counts the thread itself.** With `(2u << lane) - 1u` every slot shifts by one. The tests report "the harness's fill pattern for uninitialized memory: never written?".
- **No barrier between the warp counts and their use.** The count comes out wrong ("but there are 2550 elements > 0") and the race check reports a "Potential RAW hazard".
- **Returning early for threads past the end.** The ballot then leaves lanes out. It passed all {{checks.rows.early_return.tests_total : 0}} tests and every sanitizer check on the {{checks.machine.gpu}}, but CUDA does not define the result.

:::details Going deeper
To keep the input order, compute a [[prefix sum]] of the keep flags (puzzles 12 and 13). The sum before an element is its exact output index, so no atomic is needed to place it.
:::
