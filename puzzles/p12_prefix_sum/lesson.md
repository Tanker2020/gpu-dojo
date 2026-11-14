# Puzzle 12: Prefix Sum

## What you will be able to do

Compute every running total of a list at once, and say which barrier protects which step.

## See it

A **prefix sum**, also called a **scan**, replaces each number by the sum of all numbers up to and including its own. For 3, 1, 4 the prefix sum is 3, 4, 8.

A loop does this one number after another. The **Hillis-Steele** method lets every [[thread]] work in every round. In each round, a thread adds the number `offset` places to its left, and the offset doubles: 1, 2, 4.

```viz
{"type": "scan-tree", "title": "Prefix sum of eight numbers in three rounds", "mode": "scan", "values": [3, 1, 4, 1, 5, 9, 2, 6]}
```

Step through it. Each round has two steps: every thread reads a number into a [[register]], and after a [[barrier]] every thread writes.

## The idea

The numbers live in [[shared memory]], one slot per thread. After the round with offset `k`, slot `t` holds the sum of up to `2k` numbers ending at `t`, fewer near the left edge. After 8 rounds, every slot of a 256 thread [[block]] holds its full prefix.

Round with offset `k` has 256 - `k` additions, so the method does {{counts.hillis_steele_additions}} additions for 256 numbers, and a loop does {{counts.sequential_additions}}. It spends extra work to need fewer steps in a row. These counts come from the algorithm, not from a measurement.

**The race:** in one round, thread `t` writes slot `t` while thread `t + offset` must still read the old slot `t`. If the write comes first, the reader gets a number that is too large. Try it.

```viz
{"type": "race", "title": "Thread 2 must read x[1] before thread 1 changes it", "vars": {"x1": 1, "x2": 4},
 "threads": [{"name": "thread 1", "steps": [{"text": "add = x[0]   (the number 3)", "do": "add1 = 3"}, {"barrier": true}, {"text": "x[1] = x[1] + add   (writes 4)", "do": "x1 = x1 + add1"}]},
             {"name": "thread 2", "steps": [{"text": "add = x[1]   (reads the old value)", "do": "add2 = x1"}, {"barrier": true}, {"text": "x[2] = x[2] + add", "do": "x2 = x2 + add2"}]}],
 "orders": [{"name": "thread 1 runs first", "order": [0, 0, 0, 1, 1, 1]}],
 "check": {"expr": "x2 == 5", "good": "x[2] is 4 + 1 = 5, the right running total.", "bad": "thread 2 read the new x[1], so x[2] is too large."}}
```

So a round has four parts: read into a register, barrier, write, barrier. The second barrier makes the next round read the new values.

How often does the [[race condition]] show? The chart runs the scan of 256 numbers in 16384 blocks and compares it with a scan on the CPU.

```viz
{"type": "chart-measured", "title": "Share of wrong values, 16384 blocks of 256", "data": "race", "note": "Bars show the median; the thin box shows the range of 30 runs."}
```

Measured on the {{race.machine.gpu}}, the version with one barrier per round gave {{race.series.single_barrier.min : 0}} to {{race.series.single_barrier.max : 0}} percent wrong values. With one block, as in the tests, {{race.series.single_barrier.single_block_runs_wrong : 0}} of {{race.series.single_barrier.single_block_runs : 0}} runs were wrong. The tests cannot see this bug.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    // 1. x[t] = a[t], or 0.0f if t >= size
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        float add = 0.0f;                  // a register
        // 2. if (t >= offset): add = x[t - offset]
        __syncthreads();                   // everyone has read
        // 3. if (t >= offset): x[t] += add
        __syncthreads();                   // everyone has written
    }
    // 4. if (t < size): out[t] = x[t]
}
```

`TPB` is 256. Threads without data store 0, so they add nothing. **Guard the work, not the barrier:** the `if` lines hold only the read and the write.

## Your task

Implement `prefix_sum_block(float* out, const float* a, int size)` so that `out[i]` is `a[0] + ... + a[i]` for `i < size`.

- The launch is `<<<1, TPB>>>`: one block of 256 threads, and `size` is at most 256. Write only `out[i]` for `i < size`.
- The inputs are whole numbers from 0 to 9, so the sums are exact.
- Your source must contain `__shared__` and `__syncthreads()`. [[atomic operation|Atomics]] are not allowed.
- Tests: `size` 8 (30 points), 100 (35) and 256 (35).
- The checker also runs [[compute-sanitizer]] with its race and barrier checks. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **One barrier per round, or in place.** Reading and writing in one step (`x[t] += x[t - offset]`) passed all {{checks.rows.in_place.tests_total}} tests. The race check reported "Potential RAW hazard" or "Potential WAR hazard" and you lose the sanitizer points.
- **No barrier after the write.** Every test fails: "out[3] expected 20 but got 15". The next round reads old values.
- **Bugs that no test or tool caught:** both barriers inside the `if`, and threads without data that never store 0 into their slot, passed all tests and all three sanitizer tools. The first is undefined in CUDA. The second reads shared memory that you never wrote.

:::details Going deeper
Hillis-Steele is simple but does extra work. The Blelloch method does about one addition per number, in twice as many rounds, using an up-sweep and a down-sweep.

An **exclusive** scan leaves out the number at the position itself. Shift the result by one slot to get it.

Libraries such as CUB and Thrust scan arrays of any size. Puzzle 13 scans arrays longer than one block.
:::
